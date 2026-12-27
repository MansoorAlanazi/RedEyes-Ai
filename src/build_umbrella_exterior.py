"""RedEyes - Moody Night Umbrella HQ + Classic Reception Lobby.

Run:
  blender -b -P src/build_umbrella_exterior.py                        (preview PNGs for both shots + .blend)
  blender -b -P src/build_umbrella_exterior.py -- --shot exterior     (exterior previews only)
  blender -b -P src/build_umbrella_exterior.py -- --shot lobby        (lobby previews only)
  blender -b -P src/build_umbrella_exterior.py -- --shot all --video  (draft MP4s at 960x540)
  blender -b -P src/build_umbrella_exterior.py -- --shot all --video --final (1920x1080)
"""
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs"
BLEND_EXT = PROJECT_ROOT / "data" / "blender" / "umbrella_exterior.blend"
BLEND_LOBBY = PROJECT_ROOT / "data" / "blender" / "umbrella_lobby.blend"

FPS = 24
EXT_FRAMES = 84     # 3.5s night facility establishing shot
LOBBY_FRAMES = 96   # 4.0s interior reception lobby shot
DRAFT_RES = (960, 540)
FINAL_RES = (1920, 1080)


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    render_video = "--video" in argv
    final_res = "--final" in argv
    shot = "all"
    if "--shot" in argv:
        idx = argv.index("--shot")
        if idx + 1 < len(argv):
            shot = argv[idx + 1].lower()
    return render_video, final_res, shot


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


def set_blend_mode(mat):
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    elif hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"


def set_output(kind):
    settings = bpy.context.scene.render.image_settings
    if hasattr(settings, "media_type"):
        settings.media_type = "VIDEO" if kind == "FFMPEG" else "IMAGE"
    settings.file_format = kind


def setup_render(scene, res, total_frames, samples=28, exposure=0.0):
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
    scene.frame_start = 1
    scene.frame_end = total_frames

    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples
    if hasattr(scene.eevee, "use_bloom"):
        scene.eevee.use_bloom = True

    scene.view_settings.view_transform = "AgX"
    looks = [i.identifier for i in scene.view_settings.bl_rna.properties["look"].enum_items]
    if "AgX - Medium High Contrast" in looks:
        scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = exposure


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


def make_simple_mat(name, color, roughness=0.5, metallic=0.0, emission=0.0, emission_color=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = find_principled(mat)
    set_input_safe(bsdf, "Base Color", (*color, 1.0))
    set_input_safe(bsdf, "Roughness", roughness)
    set_input_safe(bsdf, "Metallic", metallic)
    if emission > 0.0:
        ec = emission_color if emission_color else color
        set_input_safe(bsdf, "Emission Color", (*ec, 1.0))
        set_input_safe(bsdf, "Emission Strength", emission)
    return mat


def make_weathered_concrete_mat(name, base_dark=(0.03, 0.035, 0.042), base_light=(0.07, 0.075, 0.085), rough=0.72):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = find_principled(mat)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 8.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*base_dark, 1.0)
    ramp.color_ramp.elements[1].color = (*base_light, 1.0)
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    set_input_safe(bsdf, "Roughness", rough)
    return mat


def make_black_marble_mat(name="BlackMarbleMat"):
    """Organic veined black marble (uses Object mapping without stretched zebra stripes)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = find_principled(mat)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    # Un-stretch across wide desk/beam scales
    mapping.inputs["Scale"].default_value = (1.6, 0.45, 0.5)

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.4
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.62
    noise.inputs["Distortion"].default_value = 2.6

    # Sharp thin veins inside deep glossy black stone
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.46
    ramp.color_ramp.elements[0].color = (0.012, 0.013, 0.016, 1.0)
    ramp.color_ramp.elements[1].position = 0.51
    ramp.color_ramp.elements[1].color = (0.42, 0.43, 0.46, 1.0)
    e2 = ramp.color_ramp.elements.new(0.55)
    e2.color = (0.016, 0.017, 0.021, 1.0)

    nt.links.new(tc.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    set_input_safe(bsdf, "Roughness", 0.14)
    set_input_safe(bsdf, "Specular IOR Level", 0.62)
    return mat


def create_umbrella_scalloped_texture(size: int = 512, name="UmbrellaScallopedTex") -> bpy.types.Image:
    """Authentic concave scalloped Umbrella Corporation emblem (approved)."""
    img = bpy.data.images.new(name, width=size, height=size, alpha=True)
    pixels = [0.0] * (size * size * 4)
    half = (size - 1) / 2.0

    r_tip = 0.94
    scallop_depth = 0.13
    border_thick = 0.048
    spoke_half = 0.022
    center_r = 0.035

    deep_red = (0.58, 0.012, 0.012, 1.0)
    silver = (0.85, 0.86, 0.88, 1.0)
    black = (0.018, 0.018, 0.022, 1.0)

    for y in range(size):
        ny = (y - half) / half
        for x in range(size):
            nx = (x - half) / half
            r = math.hypot(nx, ny)
            ang = math.atan2(ny, nx)
            rot_ang = (ang - math.pi / 2.0 + math.pi / 8.0) % (2.0 * math.pi)
            sector = int(rot_ang // (math.pi / 4.0)) % 8
            local_u = (rot_ang % (math.pi / 4.0)) - (math.pi / 8.0)
            edge_r = r_tip * (1.0 - scallop_depth * math.cos(local_u * 4.0))

            idx = (y * size + x) * 4
            if r > edge_r:
                pixels[idx:idx + 4] = [0.0, 0.0, 0.0, 0.0]
                continue

            spoke_dist = r * abs(math.sin(abs(local_u) - math.pi / 8.0))
            if r > edge_r - border_thick or r < center_r or spoke_dist < spoke_half:
                pixels[idx:idx + 4] = black
                continue

            pixels[idx:idx + 4] = deep_red if (sector % 2 == 0) else silver

    img.pixels.foreach_set(pixels)
    img.pack()
    return img


def make_emblem_material(name, img, emission_strength=0.18, roughness=0.24):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = find_principled(mat)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    set_input_safe(bsdf, "Roughness", roughness)
    set_input_safe(bsdf, "Emission Strength", emission_strength)
    set_blend_mode(mat)
    return mat


def create_office_window_tex(width=512, height=256, cols=12, rows=4, seed=42):
    rng = random.Random(seed)
    img = bpy.data.images.new(f"OfficeWin_{seed}", width=width, height=height, alpha=False)
    pixels = [0.0] * (width * height * 4)
    cw, ch = width / cols, height / rows

    lit = {}
    for r in range(rows):
        for c in range(cols):
            if rng.random() < 0.30:
                intens = rng.uniform(0.30, 0.88)
                if rng.random() < 0.62:
                    lit[(r, c)] = (0.70 * intens, 0.84 * intens, 1.0 * intens)
                else:
                    lit[(r, c)] = (1.0 * intens, 0.78 * intens, 0.50 * intens)

    for y in range(height):
        r = min(int(y / ch), rows - 1)
        fy = (y % ch) / ch
        in_y = 0.14 <= fy <= 0.88
        for x in range(width):
            c = min(int(x / cw), cols - 1)
            fx = (x % cw) / cw
            idx = (y * width + x) * 4
            if in_y and (0.08 <= fx <= 0.92) and (r, c) in lit:
                cr, cg, cb = lit[(r, c)]
                pixels[idx:idx + 4] = [cr, cg, cb, 1.0]
            else:
                pixels[idx:idx + 4] = [0.008, 0.012, 0.020, 1.0]
    img.pixels.foreach_set(pixels)
    img.pack()
    return img


def add_3d_text(name, body, loc, size, extrude=0.04, align_x="LEFT", mat=None):
    bpy.ops.object.text_add(location=loc, rotation=(math.radians(90), 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.body = body
    obj.data.size = size
    obj.data.extrude = extrude
    obj.data.bevel_depth = 0.004
    obj.data.align_x = align_x
    obj.data.align_y = "CENTER"
    obj.data.space_character = 1.04
    if mat:
        obj.data.materials.append(mat)
    return obj


def add_box(name, loc, scale, mat, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    return obj


def add_reception_props(scene, desk_top_z=0.94):
    """Adds realistic reception desk props: monitor, keyboard, mouse, phone, clipboard & pen."""
    matte_black = make_simple_mat("PropBlack", (0.03, 0.032, 0.038), roughness=0.40, metallic=0.25)
    dark_screen = make_simple_mat("PropScreen", (0.06, 0.10, 0.15), roughness=0.12, emission=0.45, emission_color=(0.35, 0.55, 0.78))
    chrome = make_simple_mat("PropChrome", (0.72, 0.74, 0.78), roughness=0.22, metallic=0.92)
    paper_mat = make_simple_mat("PropPaper", (0.86, 0.87, 0.89), roughness=0.75)
    red_led = make_simple_mat("PropRedLED", (0.95, 0.05, 0.05), emission=3.5)

    # 1. Monitor + stand on left-center of desk (facing clerk side behind desk)
    mx, my = -1.65, -2.52
    add_box("MonBase", (mx, my, desk_top_z + 0.015), (0.28, 0.20, 0.025), matte_black)
    add_box("MonNeck", (mx, my + 0.04, desk_top_z + 0.13), (0.05, 0.04, 0.22), chrome)
    add_box("MonBody", (mx, my + 0.02, desk_top_z + 0.29), (0.58, 0.035, 0.34), matte_black, rot=(0.0, 0.0, math.radians(10)))
    add_box("MonScreen", (mx, my + 0.042, desk_top_z + 0.29), (0.54, 0.01, 0.30), dark_screen, rot=(0.0, 0.0, math.radians(10)))

    # 2. Keyboard & mouse
    add_box("Keyboard", (mx + 0.02, my + 0.16, desk_top_z + 0.012), (0.42, 0.13, 0.018), matte_black)
    add_box("Mouse", (mx + 0.30, my + 0.16, desk_top_z + 0.014), (0.06, 0.10, 0.026), matte_black)

    # 3. Office reception phone
    add_box("PhoneBase", (-0.85, -2.50, desk_top_z + 0.03), (0.22, 0.18, 0.055), matte_black, rot=(math.radians(-12), 0.0, math.radians(-15)))
    add_box("PhoneHandset", (-0.91, -2.50, desk_top_z + 0.065), (0.055, 0.21, 0.035), matte_black, rot=(math.radians(-12), 0.0, math.radians(-15)))
    add_box("PhoneLED", (-0.79, -2.45, desk_top_z + 0.062), (0.018, 0.018, 0.012), red_led)

    # 4. Paper folder / clipboard & tilted pen (matches right side of desk in image_579c5a.jpg!)
    px, py = 1.05, -2.50
    add_box("Clipboard", (px, py, desk_top_z + 0.01), (0.34, 0.24, 0.015), paper_mat, rot=(0.0, 0.0, math.radians(-14)))
    bpy.ops.mesh.primitive_cylinder_add(radius=0.042, depth=0.11, location=(px + 0.32, py + 0.04, desk_top_z + 0.055))
    bpy.context.active_object.data.materials.append(matte_black)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.008, depth=0.18, location=(px + 0.33, py + 0.04, desk_top_z + 0.11), rotation=(math.radians(16), math.radians(-18), 0.0))
    bpy.context.active_object.data.materials.append(chrome)


# ==============================================================================
# SHOT 1: Darker Night Multi-Wing Umbrella Corp Campus (NO rain, NO zoom, straight pan)
# ==============================================================================
def build_exterior_scene(res, render_video, final_res):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_render(scene, res, EXT_FRAMES, samples=48 if final_res else 28, exposure=-0.15)

    # Deep midnight sky
    world = bpy.data.worlds.new("NightWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.010, 0.015, 0.028, 1.0)
    ramp.color_ramp.elements[1].position = 0.36
    ramp.color_ramp.elements[1].color = (0.001, 0.003, 0.008, 1.0)
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.70
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    concrete_dark = make_weathered_concrete_mat("ConcreteDark", (0.028, 0.032, 0.040), (0.065, 0.070, 0.080), rough=0.62)
    concrete_light = make_weathered_concrete_mat("ConcreteLight", (0.46, 0.48, 0.50), (0.56, 0.58, 0.60), rough=0.52)
    sidewalk_mat = make_weathered_concrete_mat("SidewalkMat", (0.065, 0.070, 0.078), (0.11, 0.115, 0.125), rough=0.38)
    aluminum = make_simple_mat("AnodizedAlum", (0.05, 0.058, 0.070), roughness=0.22, metallic=0.85)
    dark_text = make_simple_mat("SignDark", (0.02, 0.02, 0.025), roughness=0.32, metallic=0.25)
    red_accent = make_simple_mat("RoofRedAccent", (0.78, 0.015, 0.015), roughness=0.25, emission=2.8)
    warm_lamp = make_simple_mat("StreetLampGlow", (1.0, 0.85, 0.62), emission=16.0)
    lane_paint = make_simple_mat("LanePaint", (0.48, 0.49, 0.51), roughness=0.55)
    shrub_mat = make_simple_mat("ShrubMat", (0.018, 0.035, 0.022), roughness=0.75)
    lobby_inner = make_simple_mat("LobbyInnerBack", (0.62, 0.64, 0.66), roughness=0.5, emission=0.75)

    glass_mat = bpy.data.materials.new("CurtainGlass")
    glass_mat.use_nodes = True
    gbsdf = find_principled(glass_mat)
    set_input_safe(gbsdf, "Base Color", (0.025, 0.038, 0.055, 1.0))
    set_input_safe(gbsdf, "Roughness", 0.06)
    set_input_safe(gbsdf, "Metallic", 0.15)
    set_input_safe(gbsdf, "Specular IOR Level", 0.90)
    set_input_safe(gbsdf, "Alpha", 0.44)
    set_blend_mode(glass_mat)

    # Extra-glossy wet asphalt road
    bpy.ops.mesh.primitive_plane_add(size=220.0, location=(0.0, 0.0, 0.0))
    road = bpy.context.active_object
    rmat = bpy.data.materials.new("WetRainRoadMat")
    rmat.use_nodes = True
    rnt = rmat.node_tree
    rbsdf = find_principled(rmat)
    rtc = rnt.nodes.new("ShaderNodeTexCoord")
    rnoise = rnt.nodes.new("ShaderNodeTexNoise")
    rnoise.inputs["Scale"].default_value = 14.0
    rnoise.inputs["Detail"].default_value = 8.0
    rramp = rnt.nodes.new("ShaderNodeValToRGB")
    rramp.color_ramp.elements[0].position = 0.30
    rramp.color_ramp.elements[0].color = (0.03, 0.03, 0.03, 1.0)
    rramp.color_ramp.elements[1].position = 0.62
    rramp.color_ramp.elements[1].color = (0.34, 0.34, 0.34, 1.0)
    rnt.links.new(rtc.outputs["Object"], rnoise.inputs["Vector"])
    rnt.links.new(rnoise.outputs["Fac"], rramp.inputs["Fac"])
    rnt.links.new(rramp.outputs["Color"], rbsdf.inputs["Roughness"])
    set_input_safe(rbsdf, "Base Color", (0.010, 0.012, 0.016, 1.0))
    set_input_safe(rbsdf, "Specular IOR Level", 0.72)
    road.data.materials.append(rmat)

    for lx in (-22.0, -14.0, -6.0, 2.0, 10.0, 18.0):
        add_box(f"Lane_{lx}", (lx, -24.5, 0.012), (3.4, 0.16, 0.02), lane_paint)
    add_box("RoadEdgeLine", (0.0, -19.2, 0.012), (90.0, 0.18, 0.02), lane_paint)

    add_box("Sidewalk", (0.0, -13.0, 0.12), (90.0, 11.8, 0.24), sidewalk_mat)
    add_box("Curb", (0.0, -18.85, 0.13), (90.0, 0.32, 0.26), concrete_light)

    win_l = create_office_window_tex(512, 256, cols=10, rows=3, seed=101)
    win_r = create_office_window_tex(512, 256, cols=10, rows=3, seed=202)
    wing_mat_l = bpy.data.materials.new("WingGlassL")
    wing_mat_r = bpy.data.materials.new("WingGlassR")
    for wmat, wimg in ((wing_mat_l, win_l), (wing_mat_r, win_r)):
        wmat.use_nodes = True
        wnt = wmat.node_tree
        wbsdf = find_principled(wmat)
        wtc = wnt.nodes.new("ShaderNodeTexCoord")
        wtex = wnt.nodes.new("ShaderNodeTexImage")
        wtex.image = wimg
        wnt.links.new(wtc.outputs["Generated"], wtex.inputs["Vector"])
        set_input_safe(wbsdf, "Base Color", (0.014, 0.018, 0.028, 1.0))
        set_input_safe(wbsdf, "Metallic", 0.65)
        set_input_safe(wbsdf, "Roughness", 0.14)
        wnt.links.new(wtex.outputs["Color"], wbsdf.inputs["Emission Color"])
        set_input_safe(wbsdf, "Emission Strength", 2.1)

    for side, x_pos, wmat in (("L", -17.5, wing_mat_l), ("R", 17.5, wing_mat_r)):
        add_box(f"WingBody_{side}", (x_pos, 0.8, 5.8), (17.0, 14.0, 11.6), wmat)
        add_box(f"WingRoof_{side}", (x_pos, 0.8, 11.9), (17.8, 14.8, 0.8), concrete_dark)
        for fz in (3.8, 7.6):
            add_box(f"Spandrel_{side}_{fz}", (x_pos, -6.32, fz), (17.4, 0.35, 0.55), aluminum)
        for mx in range(-7, 8, 3):
            add_box(f"Mullion_{side}_{mx}", (x_pos + mx * 1.05, -6.34, 5.8), (0.22, 0.42, 11.6), aluminum)

    add_box("CenterCore", (0.0, -0.8, 7.6), (19.0, 16.0, 15.2), concrete_dark)
    add_box("CenterRoof", (0.0, -0.8, 15.4), (20.2, 17.2, 0.9), concrete_dark)
    add_box("CenterRedLine", (0.0, -9.4, 15.05), (20.0, 0.18, 0.24), red_accent)

    add_box("InteriorLobbyBack", (0.0, -5.8, 3.0), (14.5, 0.4, 5.6), lobby_inner)
    add_box("InteriorDeskHint", (0.0, -7.2, 0.65), (7.0, 0.8, 1.3), make_black_marble_mat("ExtDeskHint"))

    add_box("FrontGlassWall", (0.0, -8.85, 3.2), (16.2, 0.08, 6.2), glass_mat)
    for mx in (-8.0, -5.3, -2.6, 0.0, 2.6, 5.3, 8.0):
        add_box(f"AtriumMullion_{mx}", (mx, -8.92, 3.2), (0.18, 0.24, 6.4), aluminum)
    add_box("AtriumTransom", (0.0, -8.92, 3.4), (16.4, 0.24, 0.18), aluminum)

    add_box("EntranceCanopy", (0.0, -10.8, 6.25), (18.8, 4.4, 0.52), aluminum)
    add_box("CanopyGlow", (0.0, -10.4, 5.96), (14.0, 2.6, 0.06), make_simple_mat("CanopyStrip", (0.95, 0.96, 1.0), emission=4.2))

    add_box("SignFascia", (0.0, -9.05, 10.6), (17.8, 0.65, 5.2), concrete_light)

    emblem_img = create_umbrella_scalloped_texture(512, "ExtUmbrellaScalloped")
    emblem_mat = make_emblem_material("ExtUmbrellaEmblemMat", emblem_img, emission_strength=0.14, roughness=0.22)
    emblem_pos = Vector((-4.6, -9.42, 10.65))
    bpy.ops.mesh.primitive_plane_add(size=3.55, location=emblem_pos, rotation=(math.radians(90), 0.0, 0.0))
    bpy.context.active_object.data.materials.append(emblem_mat)

    add_3d_text("ExtTextUmbrella", "UMBRELLA", (-2.25, -9.40, 11.20), size=1.82, extrude=0.11, mat=dark_text)
    add_3d_text("ExtTextCorp", "CORPORATION", (2.40, -9.40, 9.72), size=0.88, extrude=0.08, align_x="CENTER", mat=dark_text)

    for px in (-10.8, 10.8):
        add_box(f"Planter_{px}", (px, -11.6, 0.48), (4.6, 1.8, 0.52), concrete_dark)
        add_box(f"Shrub_{px}", (px, -11.6, 0.95), (4.2, 1.4, 0.58), shrub_mat)

    for lx in (-22.0, -9.5, 9.5, 22.0):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.12, depth=5.6, location=(lx, -18.0, 2.8))
        bpy.context.active_object.data.materials.append(aluminum)
        add_box(f"LampArm_{lx}", (lx, -18.9, 5.55), (0.14, 1.9, 0.14), aluminum)
        add_box(f"LampHead_{lx}", (lx, -19.65, 5.45), (0.52, 0.72, 0.10), warm_lamp)

        ld = bpy.data.lights.new(f"StreetLight_{lx}", type="AREA")
        ld.color = (1.0, 0.84, 0.60)
        ld.energy = 820.0
        ld.size = 1.1
        lo = bpy.data.objects.new(f"StreetLightObj_{lx}", ld)
        lo.location = (lx, -19.65, 5.3)
        scene.collection.objects.link(lo)

    sun_d = bpy.data.lights.new("MoonLight", type="SUN")
    sun_d.color = (0.52, 0.68, 1.0)
    sun_d.energy = 0.60
    sun_o = bpy.data.objects.new("MoonLight", sun_d)
    sun_o.rotation_euler = (math.radians(52), math.radians(-18), math.radians(-26))
    scene.collection.objects.link(sun_o)

    def add_area(name, loc, rot_deg, color, energy, size):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.color = color
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)

    # Controlled wash so red stays rich deep crimson at night
    add_area("SignWash", (0.0, -16.8, 12.6), (80.0, 0.0, 0.0), (0.94, 0.96, 1.0), 1350.0, 14.0)
    add_area("LobbySpill", (0.0, -11.5, 2.8), (85.0, 0.0, 0.0), (0.92, 0.94, 1.0), 420.0, 8.0)

    for i, (cx, cy, cw, cd, ch) in enumerate((
        (-38.0, 32.0, 22.0, 16.0, 28.0),
        (40.0, 30.0, 24.0, 16.0, 32.0),
        (-12.0, 44.0, 26.0, 18.0, 36.0),
        (16.0, 48.0, 22.0, 18.0, 30.0),
    )):
        add_box(f"Skyline_{i}", (cx, cy, ch * 0.5), (cw, cd, ch), concrete_dark)

    cam = bpy.data.objects.new("ExtCam", bpy.data.cameras.new("ExtCam"))
    aim = bpy.data.objects.new("ExtAim", None)
    scene.collection.objects.link(cam)
    scene.collection.objects.link(aim)
    cam.data.clip_end = 400.0
    track = cam.constraints.new("TRACK_TO")
    track.target = aim
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam

    def key(f, pos, target, lens):
        cam.location, aim.location, cam.data.lens = pos, target, lens
        cam.keyframe_insert("location", frame=f)
        aim.keyframe_insert("location", frame=f)
        cam.data.keyframe_insert("lens", frame=f)

    # Farther back, completely straight-on (cam X == aim X), slow steady pan left->right, NO zoom
    key(1, (-3.5, -48.0, 3.60), (-3.5, -8.5, 7.2), 30.0)
    key(EXT_FRAMES, (3.5, -48.0, 3.60), (3.5, -8.5, 7.2), 30.0)

    for obj in (cam, aim):
        action = obj.animation_data.action if obj.animation_data else None
        for fc in get_action_fcurves(action):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BLEND_EXT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_EXT))

    if not render_video:
        set_output("PNG")
        scene.frame_set(1)
        scene.render.filepath = str(OUT_DIR / "shot_exterior_start_preview.png")
        bpy.ops.render.render(write_still=True)

        scene.frame_set(EXT_FRAMES)
        scene.render.filepath = str(OUT_DIR / "shot_exterior_end_preview.png")
        bpy.ops.render.render(write_still=True)
    else:
        suffix = "final" if final_res else "draft"
        set_output("FFMPEG")
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.filepath = str(OUT_DIR / f"shot_exterior_{suffix}.mp4")
        bpy.ops.render.render(animation=True)
        print("[video-done]", scene.render.filepath)


# ==============================================================================
# SHOT 2: Interior Umbrella Corp Reception Lobby + Full Desk & Props
# ==============================================================================
def build_lobby_scene(res, render_video, final_res):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_render(scene, res, LOBBY_FRAMES, samples=48 if final_res else 28, exposure=0.25)

    scene.world = bpy.data.worlds.new("LobbyWorld")
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.14, 0.15, 0.16, 1.0)
    bg.inputs["Strength"].default_value = 0.45

    wall_light = make_simple_mat("LobbyWallLight", (0.72, 0.73, 0.75), roughness=0.58)
    wall_mid = make_simple_mat("LobbyWallMid", (0.50, 0.51, 0.53), roughness=0.62)
    ceiling_mat = make_simple_mat("LobbyCeiling", (0.78, 0.79, 0.80), roughness=0.52)
    trim_white = make_simple_mat("LobbyTrimWhite", (0.86, 0.86, 0.88), roughness=0.40)
    black_marble = make_black_marble_mat("LobbyBlackMarble")
    dark_text_mat = make_simple_mat("LobbyTextBlack", (0.04, 0.04, 0.045), roughness=0.35, metallic=0.25)
    floor_mat = make_simple_mat("LobbyFloor", (0.34, 0.35, 0.37), roughness=0.25)
    downlight_glow = make_simple_mat("DownlightGlow", (1.0, 0.98, 0.95), emission=12.0)

    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, -2.5, 0.0))
    bpy.context.active_object.data.materials.append(floor_mat)

    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, -2.5, 3.05))
    ceil = bpy.context.active_object
    ceil.rotation_euler = (math.pi, 0.0, 0.0)
    ceil.data.materials.append(ceiling_mat)

    add_box("CeilingBeam", (0.0, -1.55, 2.74), (11.5, 0.42, 0.30), black_marble)

    for lx in (-2.4, -0.9, 0.6, 2.1, 3.6):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.11, depth=0.04, location=(lx, -1.05, 2.60))
        bpy.context.active_object.data.materials.append(dark_text_mat)

        bpy.ops.mesh.primitive_cylinder_add(radius=0.085, depth=0.045, location=(lx, -1.05, 2.59))
        bpy.context.active_object.data.materials.append(downlight_glow)

        ld = bpy.data.lights.new(f"Spot_{lx:.1f}", type="AREA")
        ld.color = (1.0, 0.97, 0.94)
        ld.energy = 16.0
        ld.size = 0.28
        lo = bpy.data.objects.new(f"SpotLight_{lx:.1f}", ld)
        lo.location = (lx, -1.05, 2.52)
        lo.rotation_euler = (math.radians(-10), 0.0, 0.0)
        scene.collection.objects.link(lo)

    add_box("LobbyBackWall", (0.0, 0.25, 1.55), (12.5, 0.30, 3.4), wall_mid)

    add_box("DoorGlassDark", (-3.35, 0.08, 1.15), (1.45, 0.08, 2.30),
            make_simple_mat("DoorGlassDark", (0.14, 0.16, 0.18), roughness=0.15, metallic=0.35))
    add_box("DoorTop", (-3.35, 0.05, 2.28), (1.58, 0.09, 0.08), trim_white)
    for dx in (-4.10, -2.60):
        add_box(f"DoorFrame_{dx}", (dx, 0.05, 1.15), (0.09, 0.09, 2.30), trim_white)

    add_box("LogoPanel", (1.15, 0.06, 1.72), (6.8, 0.08, 1.38), wall_light)
    add_box("SepPillar", (-2.30, 0.02, 1.55), (0.20, 0.22, 3.2), wall_mid)

    emblem_img = create_umbrella_scalloped_texture(512, "LobbyUmbrellaScalloped")
    emblem_mat = make_emblem_material("LobbyEmblemMat", emblem_img, emission_strength=0.18, roughness=0.22)
    emblem_pos = Vector((-0.82, -0.005, 1.72))
    bpy.ops.mesh.primitive_plane_add(size=0.92, location=emblem_pos, rotation=(math.radians(90), 0.0, 0.0))
    bpy.context.active_object.data.materials.append(emblem_mat)

    add_3d_text("LobbyTextUmbrella", "UMBRELLA", (-0.22, -0.005, 1.84), size=0.58, extrude=0.028, mat=dark_text_mat)
    add_3d_text("LobbyTextCorp", "CORPORATION", (1.35, -0.005, 1.44), size=0.28, extrude=0.022, align_x="CENTER", mat=dark_text_mat)

    # Reception desk with organic black marble + realistic office props
    add_box("DeskBody", (0.2, -2.55, 0.44), (7.4, 0.68, 0.88), wall_light)
    add_box("DeskTop", (0.2, -2.55, 0.90), (7.6, 0.80, 0.08), black_marble)
    add_box("DeskLip", (0.2, -2.92, 0.82), (7.4, 0.05, 0.05), trim_white)
    add_reception_props(scene, desk_top_z=0.94)

    fill_d = bpy.data.lights.new("LobbyFrontFill", type="AREA")
    fill_d.color = (0.94, 0.96, 1.0)
    fill_d.energy = 115.0
    fill_d.size = 4.5
    fill_o = bpy.data.objects.new("LobbyFrontFill", fill_d)
    fill_o.location = (0.2, -4.8, 2.2)
    fill_o.rotation_euler = (math.radians(78), 0.0, 0.0)
    scene.collection.objects.link(fill_o)

    cam = bpy.data.objects.new("LobbyCam", bpy.data.cameras.new("LobbyCam"))
    aim = bpy.data.objects.new("LobbyAim", None)
    scene.collection.objects.link(cam)
    scene.collection.objects.link(aim)
    track = cam.constraints.new("TRACK_TO")
    track.target = aim
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam

    def key(f, pos, target, lens):
        cam.location, aim.location, cam.data.lens = pos, target, lens
        cam.keyframe_insert("location", frame=f)
        aim.keyframe_insert("location", frame=f)
        cam.data.keyframe_insert("lens", frame=f)

    # Wider framing keeps FULL "UMBRELLA CORPORATION" text, doorway, downlights & desk props visible!
    key(1, (-1.85, -5.65, 1.56), (0.25, 0.0, 1.52), 30.0)
    key(LOBBY_FRAMES, (0.55, -5.25, 1.56), (0.55, 0.0, 1.54), 31.0)

    for obj in (cam, aim):
        action = obj.animation_data.action if obj.animation_data else None
        for fc in get_action_fcurves(action):
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BLEND_LOBBY.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_LOBBY))

    if not render_video:
        set_output("PNG")
        scene.frame_set(1)
        scene.render.filepath = str(OUT_DIR / "shot_lobby_start_preview.png")
        bpy.ops.render.render(write_still=True)

        scene.frame_set(LOBBY_FRAMES)
        scene.render.filepath = str(OUT_DIR / "shot_lobby_end_preview.png")
        bpy.ops.render.render(write_still=True)
    else:
        suffix = "final" if final_res else "draft"
        set_output("FFMPEG")
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.filepath = str(OUT_DIR / f"shot_lobby_{suffix}.mp4")
        bpy.ops.render.render(animation=True)
        print("[video-done]", scene.render.filepath)


def main():
    render_video, final_res, shot_arg = parse_args()
    res = FINAL_RES if final_res else DRAFT_RES

    if shot_arg in ("all", "exterior"):
        build_exterior_scene(res, render_video, final_res)
    if shot_arg in ("all", "lobby"):
        build_lobby_scene(res, render_video, final_res)

    print("[done]")


if __name__ == "__main__":
    main()