"""Find which mesh stretches.  Run: blender -b -P src/diagnose_mesh.py"""
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_blender_scene as scene_builder


def longest_edge(obj):
    """Longest edge (metres) after all modifiers are applied."""
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    points = [evaluated.matrix_world @ v.co for v in mesh.vertices]
    result = max(((points[e.vertices[0]] - points[e.vertices[1]]).length
                  for e in mesh.edges), default=0.0)
    evaluated.to_mesh_clear()
    return result


bpy.ops.wm.read_factory_settings(use_empty=True)
objs = scene_builder.import_model()
scene_builder.normalize(objs)
meshes = [o for o in objs if o.type == "MESH"]
armature = next(o for o in objs if o.type == "ARMATURE")

before = {o.name: longest_edge(o) for o in meshes}
scene_builder.lower_arms(armature)
after = {o.name: longest_edge(o) for o in meshes}

print("\n=== RESULT ===")
for o in sorted(meshes, key=lambda m: -after[m.name]):
    print(f"{o.name:30s} rest={before[o.name]:8.3f} posed={after[o.name]:8.3f} "
          f"verts={len(o.data.vertices):6d} parent={o.parent_type} "
          f"mods={[m.type for m in o.modifiers]} "
          f"material={[m.name for m in o.data.materials if m]}")
print("=== END ===")