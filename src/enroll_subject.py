from pathlib import Path
from reid import ReIDModel
from database import init_db, add_subject, add_reference_embedding

SUBJECT_ID = "SUBJ-001"
REF_DIR = Path(f"data/references/{SUBJECT_ID}")

# بيانات الشخصية الخيالية (ستبدلها لاحقاً ببيانات شخصيتك النهائية)
SUBJECT_INFO = {
    "person_id": SUBJECT_ID,
    "full_name": "Agent V-01",
    "age": 34,
    "appearance_desc": "Black coat, dark pants, sunglasses",
    "distinctive_marks": "Red glowing eyes behind sunglasses",
    "contact_number": "050-000-0000",
}


def main() -> None:
    init_db()

    if not REF_DIR.exists():
        REF_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Created folder: {REF_DIR}")
        print("Put 1-3 reference images (.jpg/.png) inside it, then run this script again.")
        return

    image_paths = sorted(
        p for p in REF_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_paths:
        print(f"No images found in {REF_DIR}. Add 1-3 reference images and re-run.")
        return

    add_subject(**SUBJECT_INFO)

    print("Loading OSNet...")
    model = ReIDModel.from_pretrained("osnet_x1_0_msmt17_combineall")

    embeddings = model.extract_embeddings_from_paths([str(p) for p in image_paths])
    for img_path, emb in zip(image_paths, embeddings):
        add_reference_embedding(SUBJECT_ID, str(img_path), emb)
        print(f"Saved embedding for: {img_path.name}")

    print(f"\nDone! Enrolled {SUBJECT_ID} with {len(image_paths)} reference image(s).")


if __name__ == "__main__":
    main()