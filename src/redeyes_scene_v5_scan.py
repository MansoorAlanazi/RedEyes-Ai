import bpy
import math
import sys
import os
from mathutils import Vector, Matrix

# ==============================================================================
# RedEyes - Blender 5.3.1 Scene Builder v5 (Cinematic Scan Upgrade)
# Model: data/blender/wesker_coat.glb (CC BY 4.0 by photon / Capcom IP)
# Do NOT commit data/blender/ to GitHub.
# ==============================================================================

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(PROJECT_ROOT, "data", "blender", "wesker_coat.glb")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
BLEND_OUT = os.path.join(PROJECT_ROOT, "data", "blender", "redeyes_scene_v5.blend")
os.makedirs(OUT_DIR, exist_ok=True)

# Grid setup: 8 rows x 13 cols = 104 clones (fills frame edge-to-edge)
NUM_ROWS = 8
NUM_COLS = 13
COL_SPACING = 0.86
ROW_SPACING = 0.90
ROW_STAGGER = 0.43  # staggered offset for alternating rows

# Target placed in the front row, dead center (Row 0, Col 6)
TARGET_ROW = 0
TARGET_COL = NUM_COLS // 2
TARGET_INDEX = TARGET_ROW * NUM_COLS + TARGET_COL

# Arm lowering settings (non-negotiable vertex bake)
ARM_DROP_DEG = 78.0

# Pure crimson red iris tint applied ON TOP of Wesker's original emissiveTexture
# Already clearly red from frame 1 (11.0), intensifies smoothly on scan lock (20.0)
EYE_GLOW_START = 11.0
EYE_GLOW_PEAK = 20.0
EYE_GLOW_STRENGTH = EYE_GLOW_PEAK

# Resolution & FPS
FPS = 24
DRAFT_RES = (960, 540)
FINAL_RES = (1920, 1080)

# Shot frame counts (24fps)
SHOT_FRAMES = {
    "emblem": 72,       # 3.0s Umbrella logo push-in
    "high_sweep": 120,  # 5.0s Diagonal high sweep over full crowd
    "side_profile": 96, # 4.0s Low side profile glide
    "scan": 240,        # 10.0s Smooth cinematic scan + dramatic target lock & hold
}


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    render_video = "--video" in argv
    final_quality = "--final" in argv
    shot = "all"
    if "--shot" in argv:
        idx = argv.index("--shot")
        if idx + 1 < len(argv):
            shot = argv[idx + 1].lower()
    return render_video, final_quality, shot


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_render_engine(scene, res, samples=24):
    prop = scene.render.bl_rna.properties["engine"]
    items = [i.identifier for i in prop.enum_items]
    if "BLENDER_EEVEE" in items:
        scene.render.engine = "BLENDER_EEVEE"
    elif "BLENDER_EEVEE_NEXT" in items:
        scene.render.engine = "BLENDER_EEVEE_NEXT"

    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS

    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples
    if hasattr(scene.eevee, "use_bloom"):
        scene.eevee.use_bloom = True
    if hasattr(scene.eevee, "bloom_intensity"):
        scene.eevee.bloom_intensity = 0.08
    if hasattr(scene.eevee, "bloom_threshold"):
        scene.eevee.bloom_threshold = 1.6

    scene.view_settings.view_transform = "AgX"
    if "AgX - Medium High Contrast" in [
        i.identifier for i in scene.view_settings.bl_rna.properties["look"].enum_items
    ]:
        scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.0


def find_principled(mat):
    if not mat or not mat.use_nodes or not mat.node_tree:
        return None
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def set_input_safe(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value


def unlink_input(node_tree, node, input_name):
    inp = node.inputs.get(input_name)
    if inp and inp.is_linked:
        for link in list(inp.links):
            node_tree.links.remove(link)


def set_blend_mode(mat):
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    elif hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"


def set_dithered_mode(mat):
    """Prevents EEVEE from alpha-sorting lashes in front of sunglasses."""
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    elif hasattr(mat, "blend_method"):
        mat.blend_method = "CLIP"


def make_invisible_mat(name):
    """Fully transparent shader so slow_eyeball_fx never blocks the glowing iris."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(transp.outputs["BSDF"], out.inputs["Surface"])
    set_blend_mode(mat)
    return mat


def make_tinted_original_eye_mat(orig_mat, strength=EYE_GLOW_STRENGTH):
    """
    Preserves the model's ORIGINAL emissiveTexture (Wesker's slit-pupil iris shape!)
    and multiplies RGB by (1.0, 0.0, 0.0) so it glows pure crimson red with zero orange shift.
    """
    new_mat = orig_mat.copy()
    new_mat.name = f"{orig_mat.name}_TARGET_RED_GLOW"
    nt = new_mat.node_tree
    bsdf = find_principled(new_mat)
    if not bsdf:
        return new_mat

    src_socket = None
    em_in = bsdf.inputs.get("Emission Color")
    if em_in and em_in.is_linked:
        src_socket = em_in.links[0].from_socket
    else:
        bc_in = bsdf.inputs.get("Base Color")
        if bc_in and bc_in.is_linked:
            src_socket = bc_in.links[0].from_socket
        else:
            for node in nt.nodes:
                if node.type == "TEX_IMAGE":
                    src_socket = node.outputs["Color"]
                    break

    if src_socket is not None:
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY"
        vm.inputs[1].default_value = (1.0, 0.0, 0.0)
        nt.links.new(src_socket, vm.inputs[0])

        unlink_input(nt, bsdf, "Emission Color")
        unlink_input(nt, bsdf, "Emission Strength")
        nt.links.new(vm.outputs["Vector"], bsdf.inputs["Emission Color"])
        set_input_safe(bsdf, "Emission Strength", strength)
        set_input_safe(bsdf, "Base Color", (0.0, 0.0, 0.0, 1.0))
        set_input_safe(bsdf, "Roughness", 0.25)
    else:
        set_input_safe(bsdf, "Emission Color", (1.0, 0.0, 0.0, 1.0))
        set_input_safe(bsdf, "Emission Strength", strength)

    return new_mat


def tune_base_materials(meshes):
    """Matte coat/shirt, natural skin, dark sleek sunglasses, non-glare dark lashes, natural clone eyes."""
    seen = set()
    for obj in meshes:
        for slot in obj.material_slots:
            mat = slot.material
            if not mat or mat.name in seen:
                continue
            seen.add(mat.name)
            bsdf = find_principled(mat)
            if not bsdf:
                continue
            nt = mat.node_tree
            n = mat.name.lower()

            # Matte coat & shirt (kills white glare speckles)
            if "coat" in n or "shirt" in n:
                set_input_safe(bsdf, "Roughness", 0.84 if "coat" in n else 0.78)
                set_input_safe(bsdf, "Specular IOR Level", 0.14)
                set_input_safe(bsdf, "Coat Weight", 0.0)

            # Natural face & hands skin (GLB originally had rough=0.0195!)
            elif "slow_head" in n or "slow_hands" in n:
                unlink_input(nt, bsdf, "Roughness")
                set_input_safe(bsdf, "Roughness", 0.62)
                set_input_safe(bsdf, "Specular IOR Level", 0.28)
                set_input_safe(bsdf, "Coat Weight", 0.0)

            # Fix eyelashes: GLB has alphaMode=BLEND & specularFactor=1.0 -> EEVEE drew them white in front of glass!
            elif "slow_lashes" in n:
                unlink_input(nt, bsdf, "Base Color")
                set_input_safe(bsdf, "Base Color", (0.02, 0.016, 0.014, 1.0))
                set_input_safe(bsdf, "Roughness", 1.0)
                set_input_safe(bsdf, "Specular IOR Level", 0.0)
                set_dithered_mode(mat)

            # Dark sleek sunglasses (Alpha=0.84 lets crimson red iris punch cleanly through without murkiness)
            elif "slow_glass" in n:
                unlink_input(nt, bsdf, "Base Color")
                unlink_input(nt, bsdf, "Alpha")
                set_input_safe(bsdf, "Base Color", (0.008, 0.008, 0.01, 1.0))
                set_input_safe(bsdf, "Roughness", 0.07)
                set_input_safe(bsdf, "Specular IOR Level", 0.38)
                set_input_safe(bsdf, "Alpha", 0.84)
                set_blend_mode(mat)

            # Matte sunglasses frame
            elif "slow_shades" in n:
                set_input_safe(bsdf, "Roughness", 0.35)
                set_input_safe(bsdf, "Specular IOR Level", 0.30)

            # Keep clones' eye textures natural, just turn off emission
            elif any(k in n for k in ("slow_iris_fx", "slow_pupil", "slow_eyeball_fx", "slow_eyes")):
                unlink_input(nt, bsdf, "Emission Strength")
                set_input_safe(bsdf, "Emission Strength", 0.0)


def apply_target_eye_glow(target_meshes):
    """
    ONLY on target character:
    - slow_iris_fx & slow_pupil: keep original emissiveTexture (exact Wesker eye shape!),
      tinted pure crimson red via VectorMath MULTIPLY (1, 0, 0).
    - slow_eyeball_fx: transparent so it doesn't dim/hide the glowing slit-pupil iris.
    - Returns list of glow materials so scan shot can smoothly ramp their emission strength.
    """
    invis_cornea_mat = make_invisible_mat("TARGET_EYEBALL_FX_CLEAR")
    glow_cache = {}
    replaced_glow = []
    replaced_clear = []

    for obj in target_meshes:
        for slot in obj.material_slots:
            mat = slot.material
            if not mat:
                continue
            n = mat.name.lower()
            if "slow_iris_fx" in n or "slow_pupil" in n:
                if mat.name not in glow_cache:
                    glow_cache[mat.name] = make_tinted_original_eye_mat(mat, EYE_GLOW_START)
                slot.material = glow_cache[mat.name]
                replaced_glow.append(f"{obj.name}:{mat.name}")
            elif "slow_eyeball_fx" in n:
                slot.material = invis_cornea_mat
                replaced_clear.append(f"{obj.name}:{mat.name}")

    print(f"[target-eye] TINTED GLOW applied to {len(replaced_glow)} slot(s): {replaced_glow}")
    print(f"[target-eye] CLEAR applied to {len(replaced_clear)} slot(s): {replaced_clear}")
    return list(glow_cache.values())


def animate_eye_glow(glow_mats, shot_name, total_frames):
    """
    In 'scan' shot: target eyes are ALREADY vividly crimson from frame 1 (EYE_GLOW_START),
    and intensify smoothly into EYE_GLOW_PEAK as the camera locks onto him.
    In all other shots: kept at EYE_GLOW_START (subtle crimson).
    """
    for mat in glow_mats:
        bsdf = find_principled(mat)
        if not bsdf:
            continue
        inp = bsdf.inputs.get("Emission Strength")
        if not inp:
            continue
        if mat.node_tree.animation_data:
            mat.node_tree.animation_data_clear()

        if shot_name == "scan":
            lock_start = int(total_frames * 0.56)
            lock_full = int(total_frames * 0.72)
            inp.default_value = EYE_GLOW_START
            inp.keyframe_insert(data_path="default_value", frame=1)
            inp.default_value = EYE_GLOW_START * 1.15
            inp.keyframe_insert(data_path="default_value", frame=lock_start)
            inp.default_value = EYE_GLOW_PEAK
            inp.keyframe_insert(data_path="default_value", frame=lock_full)
            inp.default_value = EYE_GLOW_PEAK
            inp.keyframe_insert(data_path="default_value", frame=total_frames)
        else:
            inp.default_value = EYE_GLOW_START


# ------------------------------------------------------------------------------
# NON-NEGOTIABLE: Freeze imported pose into mesh, then vertex-bake arm drop
# ------------------------------------------------------------------------------
def freeze_imported_pose(meshes):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        world_mat = obj.matrix_world.copy()
        eval_obj = obj.evaluated_get(depsgraph)
        new_mesh = bpy.data.meshes.new_from_object(eval_obj)
        new_mesh.name = f"{obj.name}_Frozen"
        obj.data = new_mesh
        obj.modifiers.clear()
        obj.parent = None
        obj.matrix_world = world_mat


def _collect_bone_descendants(armature, root_bone_name):
    bone = armature.data.bones.get(root_bone_name)
    if not bone:
        return set()
    names = {bone.name}
    stack = [bone]
    while stack:
        b = stack.pop()
        for child in b.children:
            if child.name not in names:
                names.add(child.name)
                stack.append(child)
    return names


def _rotate_point_around_axis(p, pivot, axis, angle_rad):
    rel = p - pivot
    rot = Matrix.Rotation(angle_rad, 3, axis)
    return pivot + (rot @ rel)


def bake_arms(armature, meshes, drop_deg=ARM_DROP_DEG):
    if not armature:
        return

    left_root = "ValveBiped.Bip01_L_UpperArm_24"
    right_root = "ValveBiped.Bip01_R_UpperArm_39"

    if left_root not in armature.data.bones:
        for b in armature.data.bones:
            if "l_upperarm" in b.name.lower():
                left_root = b.name
                break
    if right_root not in armature.data.bones:
        for b in armature.data.bones:
            if "r_upperarm" in b.name.lower():
                right_root = b.name
                break

    arm_mat = armature.matrix_world
    side_configs = []
    for root_name in (left_root, right_root):
        bone = armature.data.bones.get(root_name)
        if not bone:
            continue
        group_names = _collect_bone_descendants(armature, root_name)
        pivot_world = arm_mat @ bone.head_local
        tail_world = arm_mat @ bone.tail_local
        axis = Vector((0.0, 1.0, 0.0))
        rad_pos = math.radians(drop_deg)
        rad_neg = -rad_pos
        z_pos = _rotate_point_around_axis(tail_world, pivot_world, axis, rad_pos).z
        z_neg = _rotate_point_around_axis(tail_world, pivot_world, axis, rad_neg).z
        angle = rad_pos if z_pos < z_neg else rad_neg
        side_configs.append((group_names, pivot_world, axis, angle))

    for obj in meshes:
        vg_map = {vg.index: vg.name for vg in obj.vertex_groups}
        mw = obj.matrix_world
        mw_inv = mw.inverted()
        for v in obj.data.vertices:
            total_w_by_side = []
            for group_names, pivot_w, axis, angle in side_configs:
                w = 0.0
                for g in v.groups:
                    if vg_map.get(g.group) in group_names:
                        w += g.weight
                if w > 0.01:
                    total_w_by_side.append((min(w, 1.0), pivot_w, axis, angle))
            if not total_w_by_side:
                continue
            p_world = mw @ v.co
            new_p = p_world.copy()
            for w, pivot_w, axis, angle in total_w_by_side:
                rot_p = _rotate_point_around_axis(p_world, pivot_w, axis, angle * w)
                new_p = new_p.lerp(rot_p, w)
            v.co = mw_inv @ new_p
        obj.data.update()


def import_and_prepare_wesker():
    bpy.ops.import_scene.gltf(filepath=MODEL_PATH)
    imported = list(bpy.context.selected_objects)
    armature = next((o for o in imported if o.type == "ARMATURE"), None)
    meshes = [o for o in imported if o.type == "MESH"]

    bpy.context.view_layer.update()

    bake_arms(armature, meshes, ARM_DROP_DEG)
    freeze_imported_pose(meshes)

    for obj in list(imported):
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)

    bpy.context.view_layer.update()
    all_corners = []
    for obj in meshes:
        for corner in obj.bound_box:
            all_corners.append(obj.matrix_world @ Vector(corner))

    min_x = min(c.x for c in all_corners)
    max_x = max(c.x for c in all_corners)
    min_y = min(c.y for c in all_corners)
    max_y = max(c.y for c in all_corners)
    min_z = min(c.z for c in all_corners)
    max_z = max(c.z for c in all_corners)

    height = max(max_z - min_z, 0.001)
    scale_factor = 1.84 / height
    center_x = 0.5 * (min_x + max_x)
    center_y = 0.5 * (min_y + max_y)

    template_root = bpy.data.objects.new("Wesker_Template_Root", None)
    bpy.context.scene.collection.objects.link(template_root)

    for obj in meshes:
        obj.parent = template_root
        obj.location.x -= center_x
        obj.location.y -= center_y
        obj.location.z -= min_z

    template_root.scale = (scale_factor, scale_factor, scale_factor)
    bpy.context.view_layer.update()

    for obj in meshes:
        mw = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = mw
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    bpy.data.objects.remove(template_root, do_unlink=True)
    tune_base_materials(meshes)
    return meshes


# ------------------------------------------------------------------------------
# Umbrella Lab Environment & Procedural 512x512 Emblem
# ------------------------------------------------------------------------------
def create_umbrella_texture(size=512):
    img = bpy.data.images.new("Umbrella_Emblem_Tex", width=size, height=size, alpha=True)
    pixels = [0.0] * (size * size * 4)
    cx = cy = size * 0.5
    outer_r = size * 0.45
    inner_r = size * 0.14
    border_r = size * 0.49

    red = (0.78, 0.04, 0.04, 1.0)
    white = (0.93, 0.93, 0.95, 1.0)
    dark = (0.04, 0.04, 0.05, 1.0)

    for y in range(size):
        dy = y - cy
        for x in range(size):
            dx = x - cx
            dist = math.hypot(dx, dy)
            idx = (y * size + x) * 4

            angle = math.atan2(dy, dx)
            if angle < 0:
                angle += 2.0 * math.pi
            sector_local = ((angle + math.pi / 8.0) % (math.pi / 4.0)) - (math.pi / 8.0)
            oct_dist = dist * math.cos(sector_local)

            if oct_dist > border_r:
                pixels[idx:idx + 4] = (0.0, 0.0, 0.0, 0.0)
                continue

            if oct_dist > outer_r * math.cos(math.pi / 8.0) or dist < inner_r:
                pixels[idx:idx + 4] = dark
                continue

            sector = int((angle + math.pi / 8.0) // (math.pi / 4.0)) % 8
            color = red if sector % 2 == 0 else white
            pixels[idx:idx + 4] = color

    img.pixels.foreach_set(pixels)
    img.pack()
    return img


def make_simple_mat(name, color, roughness=0.5, metallic=0.0, emission=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = find_principled(mat)
    set_input_safe(bsdf, "Base Color", (*color, 1.0))
    set_input_safe(bsdf, "Roughness", roughness)
    set_input_safe(bsdf, "Metallic", metallic)
    if emission > 0.0:
        set_input_safe(bsdf, "Emission Color", (*color, 1.0))
        set_input_safe(bsdf, "Emission Strength", emission)
    return mat


def build_umbrella_lab():
    coll = bpy.data.collections.new("Umbrella_Lab")
    bpy.context.scene.collection.children.link(coll)

    def link(obj):
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        coll.objects.link(obj)
        return obj

    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 3.0, 0.0))
    floor = link(bpy.context.active_object)
    floor.name = "Lab_Floor"
    floor_mat = bpy.data.materials.new("Concrete_Floor_Mat")
    floor_mat.use_nodes = True
    nt = floor_mat.node_tree
    bsdf = find_principled(floor_mat)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.04, 0.045, 0.055, 1.0)
    ramp.color_ramp.elements[1].color = (0.11, 0.12, 0.14, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    set_input_safe(bsdf, "Roughness", 0.52)
    set_input_safe(bsdf, "Specular IOR Level", 0.35)
    floor.data.materials.append(floor_mat)

    wall_mat = make_simple_mat("Lab_Wall_Mat", (0.055, 0.06, 0.072), roughness=0.58, metallic=0.25)
    pillar_mat = make_simple_mat("Lab_Pillar_Mat", (0.09, 0.10, 0.12), roughness=0.42, metallic=0.55)
    red_strip_mat = make_simple_mat("Lab_Red_Strip", (0.95, 0.05, 0.05), roughness=0.2, emission=3.8)
    cool_strip_mat = make_simple_mat("Lab_Cool_Strip", (0.65, 0.78, 0.95), roughness=0.2, emission=2.2)

    back_y = 8.4
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, back_y, 3.8))
    back_wall = link(bpy.context.active_object)
    back_wall.scale = (28.0, 0.4, 8.2)
    back_wall.data.materials.append(wall_mat)

    for sx in (-12.5, 12.5):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx, 2.5, 3.8))
        sw = link(bpy.context.active_object)
        sw.scale = (0.4, 16.0, 8.2)
        sw.data.materials.append(wall_mat)

    for px in (-8.5, -5.0, 5.0, 8.5):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(px, back_y - 0.35, 3.8))
        pillar = link(bpy.context.active_object)
        pillar.scale = (0.65, 0.65, 8.2)
        pillar.data.materials.append(pillar_mat)

    for rz, mat, thick in ((5.85, red_strip_mat, 0.08), (1.35, pillar_mat, 0.16), (4.65, cool_strip_mat, 0.06)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, back_y - 0.25, rz))
        rail = link(bpy.context.active_object)
        rail.scale = (24.0, 0.14, thick)
        rail.data.materials.append(mat)

    tex_img = create_umbrella_texture(512)
    emblem_mat = bpy.data.materials.new("Umbrella_Emblem_Mat")
    emblem_mat.use_nodes = True
    nt = emblem_mat.node_tree
    bsdf = find_principled(emblem_mat)
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = tex_img
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
    set_input_safe(bsdf, "Roughness", 0.32)
    set_input_safe(bsdf, "Emission Strength", 0.45)
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Emission Color"])
    set_blend_mode(emblem_mat)

    emblem_pos = Vector((0.0, back_y - 0.32, 3.15))
    bpy.ops.mesh.primitive_plane_add(size=2.45, location=emblem_pos, rotation=(math.pi / 2.0, 0.0, 0.0))
    emblem_plane = link(bpy.context.active_object)
    emblem_plane.name = "Umbrella_Emblem"
    emblem_plane.data.materials.append(emblem_mat)

    return emblem_pos


# ------------------------------------------------------------------------------
# Spawn 104 Clones (linked mesh data for fast EEVEE & low VRAM)
# ------------------------------------------------------------------------------
def spawn_crowd(template_meshes):
    crowd_coll = bpy.data.collections.new("Wesker_Crowd")
    bpy.context.scene.collection.children.link(crowd_coll)

    target_pos = Vector((0.0, 0.0, 0.0))
    target_meshes = []

    idx = 0
    for r in range(NUM_ROWS):
        y = r * ROW_SPACING
        stagger = ROW_STAGGER if (r % 2 == 1) else 0.0
        for c in range(NUM_COLS):
            x = (c - (NUM_COLS - 1) * 0.5) * COL_SPACING + stagger
            is_target = (idx == TARGET_INDEX)
            pos = Vector((x, y, 0.0))
            if is_target:
                target_pos = pos.copy()

            for src in template_meshes:
                dup = src.copy()
                if is_target:
                    dup.data = src.data.copy()
                    target_meshes.append(dup)
                dup.name = f"{'TARGET' if is_target else 'CLONE'}_{idx:03d}_{src.name}"
                dup.location = src.location + pos
                crowd_coll.objects.link(dup)
            idx += 1

    for src in template_meshes:
        bpy.data.objects.remove(src, do_unlink=True)

    glow_mats = apply_target_eye_glow(target_meshes)
    return target_pos, glow_mats


def setup_lighting_and_world(scene, target_pos):
    world = bpy.data.worlds.new("Lab_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.022, 0.028, 0.042, 1.0)
        bg.inputs["Strength"].default_value = 0.65

    def add_area(name, loc, rot_deg, energy, size, color):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        return lobj

    add_area("Key_Overhead", (0.0, 2.2, 7.2), (10.0, 0.0, 0.0), 1550.0, 9.5, (0.86, 0.91, 1.0))
    add_area("Front_Fill", (0.0, -4.8, 3.2), (68.0, 0.0, 0.0), 340.0, 6.5, (0.95, 0.93, 0.90))
    add_area("Back_Rim", (0.0, 7.4, 5.2), (-128.0, 0.0, 0.0), 900.0, 8.5, (0.72, 0.84, 1.0))
    add_area("Umbrella_Red_Accent", (0.0, 7.6, 3.6), (-95.0, 0.0, 0.0), 260.0, 3.8, (1.0, 0.14, 0.14))

    # Subtle theatrical rim/edge spotlight to carve the target man out cleanly during 'scan'
    spot_data = bpy.data.lights.new("Target_Scan_Rim", type="SPOT")
    spot_data.energy = 120.0
    spot_data.color = (0.78, 0.86, 1.0)
    spot_data.spot_size = math.radians(32.0)
    spot_data.spot_blend = 0.65
    spot_obj = bpy.data.objects.new("Target_Scan_Rim", spot_data)
    scene.collection.objects.link(spot_obj)
    spot_obj.location = (target_pos.x, target_pos.y + 1.15, 2.95)
    spot_obj.rotation_euler = (math.radians(-135.0), 0.0, 0.0)
    return spot_obj


# ------------------------------------------------------------------------------
# Camera Rig & 4 Shots Animation
# ------------------------------------------------------------------------------
def make_camera(scene, name="Main_Cam", lens=42.0):
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens
    cobj = bpy.data.objects.new(name, cdata)
    scene.collection.objects.link(cobj)
    scene.camera = cobj
    return cobj


def make_target_empty(scene, name="Cam_Target"):
    empty = bpy.data.objects.new(name, None)
    scene.collection.objects.link(empty)
    return empty


def point_camera_at(cam, target_empty):
    cam.constraints.clear()
    c = cam.constraints.new(type="TRACK_TO")
    c.target = target_empty
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"


def keyframe_vec(obj, frame, loc):
    obj.location = loc
    obj.keyframe_insert(data_path="location", frame=frame)


def get_action_fcurves(action):
    if not action:
        return []
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    fcurves = []
    for layer in getattr(action, "layers", []):
        for strip in getattr(layer, "strips", []):
            for bag in getattr(strip, "channelbags", []):
                fcurves.extend(getattr(bag, "fcurves", []))
    return fcurves


def configure_shot(scene, cam, cam_target, shot_name, target_pos, emblem_pos, glow_mats, target_rim):
    if cam.animation_data:
        cam.animation_data_clear()
    if cam_target.animation_data:
        cam_target.animation_data_clear()

    total_frames = SHOT_FRAMES[shot_name]
    scene.frame_start = 1
    scene.frame_end = total_frames
    cam.data.clip_end = 100.0

    # Reset DoF & rim light by default
    cam.data.dof.use_dof = False
    target_rim.hide_render = (shot_name != "scan")

    if shot_name == "emblem":
        cam.data.lens = 50.0
        keyframe_vec(cam, 1, (0.0, emblem_pos.y - 6.6, emblem_pos.z + 0.15))
        keyframe_vec(cam, total_frames, (0.0, emblem_pos.y - 4.6, emblem_pos.z))
        keyframe_vec(cam_target, 1, emblem_pos)
        keyframe_vec(cam_target, total_frames, emblem_pos)
        preview_frame = total_frames // 2

    elif shot_name == "high_sweep":
        cam.data.lens = 42.0
        keyframe_vec(cam, 1, (-2.2, -5.8, 5.10))
        keyframe_vec(cam, total_frames, (2.2, -5.3, 4.75))
        keyframe_vec(cam_target, 1, (-0.5, 2.2, 1.15))
        keyframe_vec(cam_target, total_frames, (0.5, 2.4, 1.15))
        preview_frame = total_frames // 2

    elif shot_name == "side_profile":
        cam.data.lens = 38.0
        keyframe_vec(cam, 1, (-7.2, -0.8, 1.66))
        keyframe_vec(cam, total_frames, (-7.2, 3.8, 1.66))
        keyframe_vec(cam_target, 1, (0.0, 0.2, 1.54))
        keyframe_vec(cam_target, total_frames, (0.0, 4.2, 1.54))
        preview_frame = total_frames // 2

    elif shot_name == "scan":
        # Upgraded theatrical scan shot: 65mm compression, smooth ease-out lock,
        # shallow DoF bokeh separating the target from rear clones, slow dramatic push-in.
        cam.data.lens = 65.0
        cam.data.dof.use_dof = True
        cam.data.dof.focus_object = cam_target
        cam.data.dof.aperture_fstop = 2.8

        scan_y = target_pos.y - 2.30
        lock_frame = int(total_frames * 0.62)  # arrives smoothly on target at ~6.2s
        hold_push_y = target_pos.y - 1.52      # slow, menacing push-in over final ~3.8s

        keyframe_vec(cam, 1, (-3.45, scan_y, 1.60))
        keyframe_vec(cam, lock_frame, (target_pos.x, scan_y, 1.60))
        keyframe_vec(cam, total_frames, (target_pos.x, hold_push_y, 1.63))

        keyframe_vec(cam_target, 1, (-3.45, target_pos.y, 1.57))
        keyframe_vec(cam_target, lock_frame, (target_pos.x, target_pos.y, 1.58))
        keyframe_vec(cam_target, total_frames, (target_pos.x, target_pos.y, 1.62))
        preview_frame = total_frames
    else:
        raise ValueError(f"Unknown shot: {shot_name}")

    # Smooth BEZIER ease-in-out on ALL shots (including scan for silky arrival & push-in)
    for obj in (cam, cam_target):
        action = obj.animation_data.action if obj.animation_data else None
        for fc in get_action_fcurves(action):
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"

    animate_eye_glow(glow_mats, shot_name, total_frames)
    scene.frame_set(preview_frame)
    return preview_frame


def set_output(scene, kind):
    settings = scene.render.image_settings
    if hasattr(settings, "media_type"):
        settings.media_type = "VIDEO" if kind == "FFMPEG" else "IMAGE"
    settings.file_format = kind


def render_image(scene, out_path):
    set_output(scene, "PNG")
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[preview] {out_path}")


def render_video_file(scene, out_path):
    set_output(scene, "FFMPEG")
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.filepath = out_path
    bpy.ops.render.render(animation=True)
    print(f"[video] {out_path}")


def main():
    render_video, final_quality, shot_arg = parse_args()
    res = FINAL_RES if final_quality else DRAFT_RES
    samples = 48 if final_quality else 20

    clear_scene()
    scene = bpy.context.scene
    setup_render_engine(scene, res, samples=samples)

    template_meshes = import_and_prepare_wesker()
    emblem_pos = build_umbrella_lab()
    target_pos, glow_mats = spawn_crowd(template_meshes)
    target_rim = setup_lighting_and_world(scene, target_pos)

    cam = make_camera(scene)
    cam_target = make_target_empty(scene)
    point_camera_at(cam, cam_target)

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT)
    print(f"[saved] {BLEND_OUT}")

    shots_to_run = (
        ["emblem", "high_sweep", "side_profile", "scan"]
        if shot_arg == "all"
        else [shot_arg]
    )

    if not render_video:
        for s in shots_to_run:
            configure_shot(scene, cam, cam_target, s, target_pos, emblem_pos, glow_mats, target_rim)
            render_image(scene, os.path.join(OUT_DIR, f"shot_{s}_preview.png"))
            if s == "high_sweep":
                render_image(scene, os.path.join(OUT_DIR, "blender_wide_preview.png"))
            if s == "scan":
                render_image(scene, os.path.join(OUT_DIR, "blender_target_preview.png"))
    else:
        suffix = "final" if final_quality else "draft"
        for s in shots_to_run:
            configure_shot(scene, cam, cam_target, s, target_pos, emblem_pos, glow_mats, target_rim)
            render_video_file(scene, os.path.join(OUT_DIR, f"shot_{s}_{suffix}.mp4"))

    print("[done]")


if __name__ == "__main__":
    main()