"""Exercise the actual, locally built spring and XPBD implementations."""

import json
import subprocess
from pathlib import Path

import numpy as np
from avatar_rig_kit._tooling import read_glb, read_primitive
from cloak import CLOTH
from motion import CLIPS, turn_indices
from patterns import BASES, ROOT, Form, base_dir, stem


def streams(doc, name):
    attrs, f, _ = read_primitive(doc, name)
    tags = {
        "POSITION": "position",
        "NORMAL": "normal",
        "TEXCOORD_0": "uv",
        "COLOR_0": "color",
        "JOINTS_0": "skinIndex",
        "WEIGHTS_0": "skinWeight",
    }
    out = {tag: [attrs[k].ravel().tolist(), attrs[k].shape[1]] for k, tag in tags.items() if k in attrs}
    return {"attributes": out, "triangles": f.ravel().tolist()}


def prepare(b, doc):
    clips = []
    for key in CLIPS:
        with np.load(base_dir(b.base) / "clips" / (key + ".npz")) as a:
            names = a["bone_names"].tolist()
            use = [i for i, j in enumerate(names) if j in b.j]
            q = a["rot_xyzw"][:, use].astype(float)
            q /= np.linalg.norm(q, axis=-1, keepdims=True)
            clips.append(
                {
                    "name": key,
                    "joints": [b.j[names[i]] for i in use],
                    "fps": float(a["fps"]),
                    "quaternions": q.reshape(len(q), -1).tolist(),
                }
            )
    walk = next(clip for clip in clips if clip["name"] == "walk")
    frames = walk["quaternions"]
    turn = [frames[i] for i in turn_indices(len(frames))]
    clips.append({**walk, "name": "turn", "quaternions": turn})
    inv = doc.array(doc.data["skins"][0]["inverseBindMatrices"])
    return {
        "gltf": doc.data,
        "clips": clips,
        "body": streams(b.doc, "Body"),
        "panel": streams(doc, CLOTH["panelMesh"]),
        "yoke": streams(doc, CLOTH["yokeMesh"]),
        "inverse": inv.transpose(0, 2, 1).reshape(-1, 16).tolist(),
    }


def probe(work, wearables):
    results = {}
    for base in BASES[:2]:
        glb = wearables / "explorer-survey-cloak" / (stem("survey-cloak", base, "desktop") + ".glb")
        req = prepare(Form(base, "desktop"), read_glb(glb))
        res = subprocess.run(
            ["node", str(Path(__file__).with_name("cloth_probe.mjs")), str(work / (base + ".f32"))],
            input=json.dumps(req),
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode:
            raise RuntimeError(res.stderr)
        results[base] = json.loads(res.stdout)
        print("Runtime", base, results[base], flush=True)
    (work / "cloth.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    import sys

    temp = Path(sys.argv[1]).resolve()
    probe(temp, temp / "wearables")
