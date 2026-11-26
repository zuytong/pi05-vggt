"""Audit fixed spatial-policy paths and task/teacher gradients without training."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.training import optimizer

from model_runtime import Samples, load_model, make_config, merge, tree_digest
from train_robotwin import make_projector, objective


BACKBONE = "adc40c9dd231f0fadc112ebc0e5012ca3364808feda6abf3b1c52c2b778b03e0"


def norm(tree):
    return jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32)**2) for x in jax.tree.leaves(tree)))


def dot(a, b):
    return sum(jnp.sum(x.astype(jnp.float32)*y.astype(jnp.float32))
               for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True))


@jax.jit
def compare_gradients(a,b):
    na,nb = norm(a),norm(b)
    difference = jax.tree.map(lambda x,y:x-y,a,b)
    return {"B_gradient_norm":na,"C0_gradient_norm":nb,
            "gradient_relative_l2":norm(difference)/jnp.maximum(na,1e-12),
            "gradient_cosine":dot(a,b)/jnp.maximum(na*nb,1e-12)}


def scalars(values):
    result = {key:float(value) for key,value in values.items()}
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("A diagnostic value is nonfinite")
    return result


def select_samples(manifest):
    chosen = []
    for task in ("stack_blocks_three","blocks_ranking_size"):
        episodes = set()
        for index,sample in enumerate(manifest["samples"]["validation"]):
            if sample["task"] == task and sample["episode"] not in episodes:
                episodes.add(sample["episode"])
                chosen.append((index,sample))
                if len(episodes) == 4:
                    break
        if len(episodes) != 4:
            raise ValueError("Four distinct validation trajectories per task are required")
    return chosen


def restore(path,template):
    with np.load(path,allow_pickle=False) as archive:
        adapters = {key:archive["/".join(key)] for key in template}
        projector = {key.removeprefix("projector/"):archive[key] for key in archive.files if key.startswith("projector/")}
    if any(value.shape != template[key].shape or not np.isfinite(value).all() for key,value in adapters.items()):
        raise ValueError("The diagnostic checkpoint has invalid adapters")
    return jax.device_put(adapters),jax.device_put(projector)


def replay(graph,frozen,adapters,projector,observation,actions,teacher,mask,rng,aligned,weight):
    params = {"adapters":adapters}
    if aligned:
        params["projector"] = projector
    tx = optimizer.AdamW().create(optax.linear_schedule(5e-5/20,5e-5,19))
    state = tx.init(params)

    @jax.jit
    def update(frozen,params,state,rng,observation,actions,teacher):
        def loss(candidate):
            action,alignment = objective(graph,frozen,candidate,rng,observation,actions,teacher,mask,aligned)
            return action+weight*alignment,(action,alignment)
        (total,(action,alignment)),gradients = jax.value_and_grad(loss,has_aux=True)(params)
        updates,new_state = tx.update(gradients,state,params)
        return optax.apply_updates(params,updates),new_state,{
            "loss":total,"action_loss":action,"alignment_loss":alignment,
            "adapter_gradient":optax.global_norm(gradients["adapters"]),
            "adapter_update":optax.global_norm(updates["adapters"])}

    changed,new_state,metrics = update(frozen,params,state,rng,observation,actions,teacher if aligned else None)
    result = scalars(metrics)
    del changed,new_state,state,update
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mode",choices=("equivalence","gradients"),required=True)
    parser.add_argument("--seed",type=int,choices=(42,43),required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    if jax.default_backend() != "gpu":
        raise ValueError("The diagnostic requires the original GPU backend")
    spec = json.loads((args.reference/"inputs/model-spec.json").read_text())
    cfg,graph_b,frozen,initial = load_model(spec,capture=False,seed=args.seed)
    frozen_hash = tree_digest(frozen)
    if frozen_hash != BACKBONE:
        raise ValueError("The shared backbone changed")
    cfg_c = make_config(spec,lora=True,capture=True)
    graph_c,_ = nnx.split(nnx.eval_shape(cfg_c.model.create,jax.random.key(args.seed)))
    data = Samples(args.reference/"data",spec,cfg)
    selected = select_samples(data.manifest)
    initial_projector = make_projector(args.seed)
    mask = jnp.asarray(data.mask)
    protocol = json.loads((args.output.parents[1]/"protocol.json").read_text())
    tolerances = protocol["strict_diagnostic_tolerances"]

    @jax.jit
    def loss_b(frozen,adapters,rng,observation,actions):
        return jax.value_and_grad(lambda candidate:jnp.mean(
            merge(graph_b,frozen,candidate).compute_loss(rng,observation,actions,train=False)))(adapters)

    @jax.jit
    def loss_c0(frozen,adapters,projector,rng,observation,actions,teacher):
        def loss(candidate):
            action,alignment = objective(graph_c,frozen,candidate,rng,observation,actions,teacher,mask,True)
            return action+0.0*alignment,(action,alignment)
        return jax.value_and_grad(loss,has_aux=True)({"adapters":adapters,"projector":projector})

    @jax.jit
    def sample_b(frozen,adapters,rng,observation):
        return merge(graph_b,frozen,adapters).sample_actions(rng,observation)

    @jax.jit
    def sample_c(frozen,adapters,rng,observation):
        return merge(graph_c,frozen,adapters).sample_actions(rng,observation)

    @jax.jit
    def coupled(frozen,adapters,projector,rng,observation,actions,teacher,view_mask):
        def components(candidate):
            return jnp.stack(objective(graph_c,frozen,{"adapters":candidate,"projector":projector},
                                       rng,observation,actions,teacher,view_mask,True))
        values,pullback = jax.vjp(components,adapters)
        action_grad = pullback(jnp.array([1.,0.]))[0]
        align_grad = pullback(jnp.array([0.,1.]))[0]
        na,ng = norm(action_grad),norm(align_grad)
        inner = dot(action_grad,align_grad)
        return {"action_loss":values[0],"alignment_loss":values[1],"action_gradient_norm":na,
                "alignment_gradient_norm":ng,"gradient_dot":inner,
                "gradient_cosine":inner/jnp.maximum(na*ng,1e-12)}

    rows = []
    with (args.output/"records.jsonl").open("x") as stream:
        states = ("initial","B500","C500") if args.mode == "equivalence" else ("initial","C500")
        for state in states:
            adapters,projector = initial,initial_projector
            if state != "initial":
                adapters,saved_projector = restore(args.reference/f"seed{args.seed}/train-{state[0]}/adapters_0500.npz",initial)
                if state == "C500":
                    projector = saved_projector
            for index,sample in selected:
                observation,actions = data.batch(sample)
                teacher = jnp.asarray(data.teacher(sample))
                rng = jax.random.fold_in(jax.random.key(2718),index)
                base = {"seed":args.seed,"state":state,"task":sample["task"],"episode":sample["episode"],
                        "frame":sample["frame"],"validation_index":index}
                if args.mode == "equivalence":
                    value_b,grad_b = loss_b(frozen,adapters,rng,observation,actions)
                    (value_c,(action_c,align_c)),grad_c = loss_c0(frozen,adapters,projector,rng,observation,actions,teacher)
                    metrics = scalars(compare_gradients(grad_b,grad_c["adapters"]))
                    metrics.update(B_action_loss=float(value_b),C0_action_loss=float(action_c),
                                   action_loss_abs_difference=abs(float(value_b)-float(action_c)),
                                   C0_projector_gradient_norm=float(norm(grad_c["projector"])))
                    metrics["strict_loss_close"] = bool(np.isclose(float(value_b),float(value_c),atol=tolerances["action_loss_atol"],rtol=tolerances["action_loss_rtol"]))
                    metrics["strict_gradient_close"] = metrics["gradient_relative_l2"] <= tolerances["gradient_relative_l2"] and metrics["gradient_cosine"] >= tolerances["gradient_cosine_minimum"]
                    if sample == next(x for _,x in selected if x["task"] == sample["task"]):
                        expected = np.asarray(sample_b(frozen,adapters,rng,observation))
                        actual = np.asarray(sample_c(frozen,adapters,rng,observation))
                        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                            raise ValueError("An action sample is nonfinite")
                        metrics.update(action_max_abs_difference=float(np.max(np.abs(expected-actual))),
                                       strict_actions_close=bool(np.allclose(actual,expected,atol=tolerances["action_sample_atol"],rtol=tolerances["action_sample_rtol"])))
                    record = {**base,**metrics}
                    rows.append(record);stream.write(json.dumps(record)+"\n");stream.flush();print(json.dumps(record),flush=True)
                    del grad_b,grad_c
                else:
                    views = ["all"] if state == "initial" else ["all","head","left_wrist","right_wrist"]
                    for view in views:
                        view_mask = data.mask.copy()
                        contribution = 1.0
                        if view != "all":
                            camera = ["head","left_wrist","right_wrist"].index(view)
                            view_mask[:]=0
                            view_mask[:,camera]=data.mask[:,camera]
                            contribution = 1/3
                        metrics = scalars(coupled(frozen,adapters,projector,rng,observation,actions,teacher,jnp.asarray(view_mask)))
                        for weight in (0.1,0.01):
                            suffix = "0_1" if weight == 0.1 else "0_01"
                            scaled = weight*contribution
                            metrics[f"weighted_alignment_to_action_norm_{suffix}"] = scaled*metrics["alignment_gradient_norm"]/max(metrics["action_gradient_norm"],1e-12)
                            metrics[f"sgd_action_descent_ratio_{suffix}"] = 1+scaled*metrics["gradient_dot"]/max(metrics["action_gradient_norm"]**2,1e-24)
                        record = {**base,"view":view,"actual_loss_contribution":contribution,**metrics}
                        rows.append(record);stream.write(json.dumps(record)+"\n");stream.flush();print(json.dumps(record),flush=True)
            if state != "initial":
                del adapters,projector
    if args.mode == "equivalence":
        sample = data.manifest["samples"]["train"][np.random.default_rng(args.seed).permutation(len(data.manifest["samples"]["train"]))[0]]
        observation,actions = data.batch(sample)
        teacher = jnp.asarray(data.teacher(sample))
        rng = jax.random.fold_in(jax.random.key(args.seed),0)
        replayed = {}
        for name,graph,aligned,weight in (("B",graph_b,False,0.0),("C0",graph_c,True,0.0),("C0_1",graph_c,True,0.1)):
            replayed[name] = replay(graph,frozen,initial,initial_projector,observation,actions,teacher,mask,rng,aligned,weight)
        (args.output/"first-update-replay.json").write_text(json.dumps({"sample":sample,"ephemeral_updates":replayed,
            "scope":"No checkpoint written; the initial parameters are not replaced"},indent=2)+"\n")
    if tree_digest(frozen) != frozen_hash:
        raise ValueError("The diagnostic changed a frozen tensor")
    output = {"passed":True,"mode":args.mode,"seed":args.seed,"records":len(rows),"selected_validation_anchors":len(selected),
              "frozen_sha256":frozen_hash,"frozen_unchanged":True,"seconds":time.perf_counter()-started,
              "data_manifest_sha256":hashlib.sha256((args.reference/"data/manifest.json").read_bytes()).hexdigest(),
              "scope":"Read-only diagnostics; gradient-direction estimates are not AdamW update effects"}
    (args.output/"verification.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output),flush=True)


if __name__ == "__main__":
    main()
