"""Audit the existing teacher/student pixel geometry without updating training artifacts."""

import argparse
import ast
import contextlib
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image


ROOT = Path("/data/pi_robotwin_vggt")
DATA = ROOT / "experiments/spatial_v1/data"
FROZEN = ROOT / "experiments/spatial_v1/tools"
VGGT = Path("/data/pi_vggt_sf/sources/vggt")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1 << 20),b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finish(output,name,result):
    result.update(checked_at=datetime.now().astimezone().isoformat(),audit_source_sha256=digest(Path(__file__)))
    (output/f"{name}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("files","samples","offset_fields","source_sha256")}),flush=True)


def inputs(output):
    import h5py

    codec = load_module("robotwin_audit_codec",ROOT/"sources/RoboTwin/data/decode_image_bit.py")
    manifest = read(DATA/"manifest.json")
    if tuple(manifest["camera_order"]) != CAMERAS:
        raise ValueError("The teacher camera order differs")
    verification = read(DATA/"teacher-verification.json")
    if digest(DATA/"manifest.json") != verification["source_manifest_sha256"]:
        raise ValueError("The teacher cache uses another manifest")
    specification = read(DATA/"teacher/specification.json")
    if specification["align_corners"] is not True or specification["teacher_resolution"] != 518:
        raise ValueError("The consumed teacher specification differs")
    saved = {x["file"]:x["sha256"] for x in verification["files"]}
    selected = []
    for task in ("stack_blocks_three","blocks_ranking_size"):
        episodes = set()
        for sample in manifest["samples"]["validation"]:
            if sample["task"]==task and sample["episode"] not in episodes:
                selected.append(sample); episodes.add(sample["episode"])
                if len(episodes)==2:
                    break
    if len(selected)!=4:
        raise ValueError("The audit needs four distinct validation trajectories")
    chosen = {(x["task"],x["episode"],x["frame"]) for x in selected}
    preview = output/"images"
    preview.mkdir(exist_ok=True)
    files = []
    count = 0
    for sample in manifest["samples"]["train"]+manifest["samples"]["validation"]:
        raw_path = DATA/"samples"/Path(sample["teacher"]).with_suffix(".npz")
        with np.load(raw_path,allow_pickle=False) as raw, h5py.File(DATA/sample["path"],"r") as episode:
            for camera in CAMERAS:
                decoded = codec.decode_image_bit(episode[f"vision/{camera}/colors"][sample["frame"]])
                if decoded.dtype!=np.uint8 or decoded.shape!=(240,320,3) or not np.array_equal(decoded,raw[camera]):
                    raise ValueError("The teacher and student raw RGB differ")
                count += 1
                if (sample["task"],sample["episode"],sample["frame"]) in chosen:
                    name=f"{Path(sample['teacher']).stem}_{camera}_raw.png"
                    Image.fromarray(decoded).save(preview/name)
        target = DATA/"teacher"/sample["teacher"]
        sha = digest(target)
        if sha != saved[sample["teacher"]]:
            raise ValueError("A consumed teacher target changed")
        value = np.load(target,allow_pickle=False,mmap_mode="r")
        if value.shape!=(3,256,2048) or value.dtype!=np.float16 or not np.isfinite(value).all():
            raise ValueError("A consumed teacher target is invalid")
        files.append({"path":str(target),"sha256":sha})
    mask = np.load(DATA/"valid-patches.npy",allow_pickle=False)
    expected = np.zeros((3,16,16),dtype=bool); expected[:,2:14,:]=True
    if not np.array_equal(mask.reshape(3,16,16),expected):
        raise ValueError("The actual content mask differs")
    (output/"probe-samples.json").write_text(json.dumps(selected,indent=2)+"\n")
    sources = [FROZEN/"probe_teacher.py",FROZEN/"cache_teacher.py",FROZEN/"model_runtime.py",FROZEN/"train_robotwin.py",
               ROOT/"experiments/spatial_low_alignment_v1/tools/train_low_alignment.py",ROOT/"overlay/openpi/shared/image_tools.py",
               ROOT/"overlay/openpi/models/pi0.py",ROOT/"overlay/openpi/models/gemma.py",ROOT/"overlay/openpi/models/siglip.py",
               Path("/data/pi_libero/openpi/packages/openpi-client/src/openpi_client/image_tools.py"),
               VGGT/"vggt/models/aggregator.py",VGGT/"vggt/layers/patch_embed.py"]
    finish(output,"input-audit",{"passed":True,"samples_checked":len(files),"raw_camera_frames_compared":count,
                                 "train_samples":len(manifest["samples"]["train"]),"validation_samples":len(manifest["samples"]["validation"]),
                                 "teacher_targets_hashed":len(files),"valid_patches":int(expected.sum()),"camera_order":list(CAMERAS),
                                 "teacher_specification":specification,"files":files,"source_sha256":{str(p):digest(p) for p in sources}})


def student(output):
    import einops
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_api
    from openpi_client import image_tools
    from model_runtime import Samples,make_config

    if jax.default_backend()!="cpu":
        raise ValueError("The student geometry probe must run on CPU")
    spec = read(ROOT/"results/model-spec.json")
    data = Samples(DATA,spec,make_config(spec))
    reports=[]
    for sample in read(output/"probe-samples.json"):
        raw = data.raw(sample)
        observation,_ = data.batch(sample)
        if tuple(observation.images)!=IMAGE_KEYS:
            raise ValueError("The actual observation camera order differs")
        row={"task":sample["task"],"episode":sample["episode"],"frame":sample["frame"],"cameras":{}}
        for camera,key in zip(CAMERAS,IMAGE_KEYS):
            expected = np.asarray(image_tools.resize_with_pad(raw["images"][{"cam_head":"cam_high","cam_left_wrist":"cam_left_wrist","cam_right_wrist":"cam_right_wrist"}[camera]].transpose(1,2,0),224,224))
            actual=np.asarray(observation.images[key][0])
            recovered=np.rint((actual+1)*127.5).clip(0,255).astype(np.uint8)
            if not np.array_equal(expected,recovered) or not np.all(actual[:28]==-1) or not np.all(actual[196:]==-1):
                raise ValueError("The actual student resize or black padding differs")
            Image.fromarray(recovered).save(output/"images"/f"{Path(sample['teacher']).stem}_{camera}_student.png")
            row["cameras"][camera]={"shape":list(actual.shape),"padding_value":-1.,"image_transform_reproduced_exactly":True}
        reports.append(row)
    sample=read(output/"probe-samples.json")[0]
    raw=data.raw(sample)
    for index,camera in enumerate(("cam_high","cam_left_wrist","cam_right_wrist")):
        image=np.zeros((3,240,320),dtype=np.uint8); image[index]=255
        raw["images"][camera]=image
    batch=data.transform(raw)
    observation=model_api.Observation.from_dict(jax.tree.map(lambda x:np.asarray(x)[None],batch))
    dominant=[int(np.asarray(image[0,28:196]).mean(axis=(0,1)).argmax()) for image in observation.images.values()]
    if dominant!=[0,1,2]:
        raise ValueError("A camera or color channel is permuted")
    yy,xx=np.meshgrid(np.arange(240,dtype=np.float32)+.5,np.arange(320,dtype=np.float32)+.5,indexing="ij")
    coordinate_errors=[]
    for axis,field in enumerate((xx,yy)):
        resized=np.asarray(image_tools._resize_with_pad_pil(Image.fromarray(field),224,224,Image.Resampling.BILINEAR))
        for row in range(2,14):
            for column in range(16):
                value=float(resized[row*14:(row+1)*14,column*14:(column+1)*14].mean())+(40 if axis==1 else 0)
                expected=(column+.5)*20 if axis==0 else (row+.5)*20
                coordinate_errors.append(abs(value-expected))
    if max(coordinate_errors)>.1:
        raise ValueError("The actual PIL coordinate ramp differs from the nominal center geometry")
    source=ast.parse((ROOT/"overlay/openpi/models/pi0.py").read_text())
    node=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=="Pi0")
    fn=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=="embed_prefix")
    fn.decorator_list=[]
    module=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),fn],type_ignores=[])
    namespace={"jnp":jnp,"einops":einops}
    exec(compile(ast.fix_missing_locations(module),"actual_embed_prefix","exec"),namespace)
    class Encoder:
        def __call__(self,image,train=False):
            camera=int(np.asarray(image[0,28:196]).mean(axis=(0,1)).argmax())
            grid=np.stack(np.meshgrid(np.arange(16),np.arange(16),indexing="ij"),axis=-1).reshape(256,2)
            return jnp.asarray(np.concatenate([np.full((256,1),camera),grid],axis=-1)[None]),None
    dummy=SimpleNamespace(PaliGemma=SimpleNamespace(img=Encoder()))
    obs=SimpleNamespace(images=observation.images,image_masks=observation.image_masks,tokenized_prompt=None)
    tokens,mask,_=namespace["embed_prefix"](dummy,obs)
    layout=np.asarray(tokens).reshape(3,16,16,3)
    for camera in range(3):
        if not np.all(layout[camera,:,:,0]==camera) or not np.array_equal(layout[camera,:,:,1],np.broadcast_to(np.arange(16)[:,None],(16,16))) or not np.array_equal(layout[camera,:,:,2],np.broadcast_to(np.arange(16)[None,:],(16,16))):
            raise ValueError("The visual prefix order differs from camera-row-column")
    gemma=(ROOT/"overlay/openpi/models/gemma.py").read_text()
    if "visual[13]" not in gemma or "xs[0][:, :768]" not in gemma:
        raise ValueError("The inspected visual capture implementation changed")
    finish(output,"student-audit",{"passed":True,"backend":jax.default_backend(),"real_samples_checked":len(reports),
                                   "real_camera_images_checked":3*len(reports),"student_resize":[168,224],"padding_top_bottom":[28,28],
                                   "normalized_black_padding":-1.,"camera_mapping":dict(zip(CAMERAS,IMAGE_KEYS)),
                                   "actual_resize_implementation":"openpi_client.image_tools._resize_with_pad_pil, PIL BILINEAR",
                                   "coordinate_ramp_maximum_patch_mean_error_source_pixels":max(coordinate_errors),
                                   "prefix_layout_probe_shape":list(tokens.shape),"prefix_layout":"camera, then row, then column",
                                   "visual_prefix_tokens":768,"captured_block_index_zero_based":13,"captured_block_number":14,
                                   "layout_probe_scope":"Actual embed_prefix body with a labeled lightweight image encoder; no full model forward",
                                   "samples":reports})


def teacher(output):
    import torch
    import torch.nn.functional as functional

    if torch.cuda.is_available():
        raise ValueError("The geometry probe must have CUDA hidden")
    module=load_module("actual_teacher_probe",FROZEN/"probe_teacher.py")
    sample=read(output/"probe-samples.json")[0]
    with np.load(DATA/"samples"/Path(sample["teacher"]).with_suffix(".npz"),allow_pickle=False) as raw:
        images=[Image.fromarray(raw[c]) for c in CAMERAS]
    with mock.patch.object(torch.Tensor,"cuda",lambda self,*a,**k:self):
        views,mask,padded=module.prepare_images(images)
    if tuple(views.shape)!=(1,3,3,518,518) or not np.array_equal(mask,np.load(DATA/"valid-patches.npy")):
        raise ValueError("The teacher input or mask differs")
    for index,camera in enumerate(CAMERAS):
        rgb=np.rint(views[0,index].permute(1,2,0).numpy()*255).astype(np.uint8)
        Image.fromarray(rgb).save(output/"images"/f"{Path(sample['teacher']).stem}_{camera}_teacher.png")
        padded[index].save(output/"images"/f"{Path(sample['teacher']).stem}_{camera}_square.png")
    center=(torch.arange(37,dtype=torch.float32)+.5)/37*320
    yy,xx=torch.meshgrid(center,center,indexing="ij")
    field=torch.stack((xx,yy))[None]
    desired=(np.arange(16)+.5)*20
    valid=mask.reshape(3,16,16)[0]
    metrics={};offset_fields={}
    row_start=np.arange(37)*14; row_end=row_start+14
    inside=(row_start>=64.75)&(row_end<=453.25)
    basis=torch.eye(37)[None,:,:,None]
    for aligned in (True,False):
        value=functional.interpolate(field,size=(16,16),mode="bilinear",align_corners=aligned)[0].numpy()
        expected=np.stack(np.meshgrid(desired,desired,indexing="xy"))
        delta=value-expected
        weights=functional.interpolate(basis,size=(16,1),mode="bilinear",align_corners=aligned)[0,:,:,0].numpy().T
        boundary=weights[:,~inside].sum(axis=1)
        affected=(boundary[:,None]>1e-7)&valid
        metrics[str(aligned)]={"maximum_x_offset_source_pixels":float(np.abs(delta[0][valid]).max()),
                               "maximum_y_offset_valid_source_pixels":float(np.abs(delta[1][valid]).max()),
                               "maximum_valid_euclidean_offset_source_pixels":float(np.sqrt(np.square(delta).sum(axis=0))[valid].max()),
                               "boundary_touching_teacher_patch_outputs_per_view":int(affected.sum()),
                               "boundary_touching_teacher_patch_outputs_three_views":int(affected.sum()*3),
                               "valid_outputs_three_views":int(mask.sum()),
                               "top_valid_row_teacher_weights":{str(i):float(x) for i,x in enumerate(weights[2]) if x>1e-7},
                               "bottom_valid_row_teacher_weights":{str(i):float(x) for i,x in enumerate(weights[13]) if x>1e-7}}
        offset_fields[str(aligned)]={"x":delta[0].tolist(),"y":delta[1].tolist(),"coordinates":value.tolist()}
    dummy=torch.zeros((1,3,1374,2048),dtype=torch.float32)
    dummy[:,:,:5]=-7777
    for camera in range(3):
        dummy[0,camera,5:,0]=camera
        dummy[0,camera,5:,1]=xx.flatten()
        dummy[0,camera,5:,2]=yy.flatten()
    fake=SimpleNamespace(aggregator=lambda x:([dummy],5))
    with mock.patch.object(torch,"autocast",lambda *a,**k:contextlib.nullcontext()):
        target=module.extract_target(fake,views)
    for camera in range(3):
        if not np.all(target[camera,:,0]==camera):
            raise ValueError("The actual teacher extraction mixed views or special tokens")
    expected_true=functional.interpolate(field,size=(16,16),mode="bilinear",align_corners=True)[0].permute(1,2,0).reshape(256,2).half().numpy()
    if not np.array_equal(target[0,:,1:3],expected_true):
        raise ValueError("The actual teacher extraction differs from its declared sampling")
    finish(output,"teacher-audit",{"passed":True,"device":"CPU","teacher_input_shape":list(views.shape),"teacher_patch_size":14,
                                   "teacher_grid":37,"student_patch_size":14,"student_grid":16,"teacher_special_tokens_removed":5,
                                   "camera_layout_probe_passed":True,"actual_extract_target_uses_align_corners_true":True,
                                   "teacher_content_band_edge_coordinates":[64.75,453.25],"student_content_band_edge_coordinates":[28,196],
                                   "metrics":metrics,"offset_fields":offset_fields,"cuda_initialized":torch.cuda.is_initialized(),
                                   "boundary_scope":"Local patch support only; global attention can mix padding information in every feature",
                                   "layout_probe_scope":"Actual extract_target body with synthetic labeled features; no VGGT forward"})


def features(output,checkpoint):
    import torch
    import torch.nn.functional as functional
    from safetensors import safe_open

    module=load_module("actual_teacher_feature_probe",FROZEN/"probe_teacher.py")
    if checkpoint is None or digest(checkpoint)!=module.WEIGHT_SHA256:
        raise ValueError("The existing frozen teacher checkpoint failed verification")
    if not torch.cuda.is_available():
        raise ValueError("The real feature audit requires the existing GPU")
    model=module.VGGT(enable_camera=False,enable_point=False,enable_depth=False,enable_track=False)
    with safe_open(checkpoint,framework="pt",device="cpu") as archive:
        parameters={k.removeprefix("aggregator."):archive.get_tensor(k) for k in archive.keys() if k.startswith("aggregator.")}
    model.aggregator.load_state_dict(parameters,strict=True)
    del parameters
    model.eval().requires_grad_(False).cuda()
    torch.cuda.reset_peak_memory_stats()
    rows=[]
    for sample in read(output/"probe-samples.json"):
        with np.load(DATA/"samples"/Path(sample["teacher"]).with_suffix(".npz"),allow_pickle=False) as raw:
            images=[Image.fromarray(raw[c]) for c in CAMERAS]
        views,mask,_=module.prepare_images(images)
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            layers,start=model.aggregator(views)
        if start!=5:
            raise ValueError("The real teacher special-token count differs")
        spatial=layers[-1][0,:,start:].float().reshape(3,37,37,2048).permute(0,3,1,2)
        targets={str(flag):functional.interpolate(spatial,size=(16,16),mode="bilinear",align_corners=flag).permute(0,2,3,1).reshape(3,256,2048).half().cpu().numpy() for flag in (True,False)}
        cached=np.load(DATA/"teacher"/sample["teacher"],allow_pickle=False)
        def difference(a,b):
            a,b=a.astype(np.float32),b.astype(np.float32)
            cosine=np.sum(a*b,axis=-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-12)
            valid=cosine[mask]
            return {"relative_l2":float(np.linalg.norm((a-b)[mask])/max(np.linalg.norm(b[mask]),1e-12)),
                    "maximum_absolute_difference":float(np.abs(a-b).max()),"mean_valid_cosine":float(valid.mean()),
                    "minimum_valid_cosine":float(valid.min()),"valid_cosine_by_row":cosine.reshape(3,16,16).mean(axis=(0,2)).tolist()}
        replay=difference(targets["True"],cached)
        row={"task":sample["task"],"episode":sample["episode"],"frame":sample["frame"],
             "cache_replay_exact":bool(np.array_equal(targets["True"],cached)),"cache_replay":replay,
             "replay_within_declared_tolerance":replay["relative_l2"]<=1e-3 and replay["mean_valid_cosine"]>=.999999,
             "candidate_false_vs_current_true":difference(targets["False"],targets["True"]),"actual_patch_start_index":start}
        rows.append(row)
        print(json.dumps(row),flush=True)
        del views,layers,spatial,targets
    finish(output,"feature-audit",{"passed":all(x["replay_within_declared_tolerance"] for x in rows),"real_teacher_forwards":len(rows),
                                   "teacher_checkpoint_sha256":module.WEIGHT_SHA256,"weights_updated":False,"existing_cache_modified":False,
                                   "replay_relative_l2_tolerance":1e-3,"replay_mean_cosine_minimum":.999999,
                                   "samples":rows,"peak_allocated_mib":torch.cuda.max_memory_allocated()/(1<<20),
                                   "scope":"Numerical cache replay and alternate sampling comparison only; no policy training or rollout"})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mode",choices=("inputs","student","teacher","features"),required=True)
    parser.add_argument("--checkpoint",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.mode=="features":
        features(args.output,args.checkpoint)
    else:
        {"inputs":inputs,"student":student,"teacher":teacher}[args.mode](args.output)


if __name__=="__main__":
    main()
