import sqlite3
from pathlib import Path
import cv2
import numpy as np

DB_PATH = Path("data/redeyes.db")


def inspect_database(db_path: Path = DB_PATH) -> None:
    if not db_path.exists():
        print(f"[ERR] Database not found: {db_path}")
        return

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        subject = conn.execute(
            "SELECT * FROM subjects WHERE person_id = ?",
            ("SUBJ-001",),
        ).fetchone()

        if not subject:
            print("[WARN] No SUBJ-001 found in subjects.")
            all_subjects = conn.execute("SELECT person_id, full_name FROM subjects").fetchall()
            print("Existing subjects:", [dict(r) for r in all_subjects])
        else:
            print("=== SUBJECT (SUBJ-001) ===")
            print(dict(subject))

        rows = conn.execute(
            """
            SELECT id, person_id, image_path, embedding
            FROM reference_embeddings
            WHERE person_id = ?
            ORDER BY id ASC
            """,
            ("SUBJ-001",),
        ).fetchall()

        print(f"\nReference embeddings count: {len(rows)}")
        for row in rows:
            img_path = Path(row["image_path"])
            exists = img_path.exists()
            size_kb = (img_path.stat().st_size / 1024) if exists else 0.0

            status = "MISSING"
            dims = None
            if exists:
                img = cv2.imread(str(img_path))
                if img is None:
                    status = "CORRUPT"
                else:
                    h, w = img.shape[:2]
                    dims = f"{w}x{h}"
                    status = "OK"

            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            vec_ok = vec.size > 0 and np.isfinite(norm) and abs(norm - 1.0) < 0.05

            print(
                f"[{row['id']:02d}] {status} | {size_kb:.1f} KB | {dims} | "
                f"dim={vec.size} | norm={norm:.3f} (unit={vec_ok}) | {img_path}"
            )


if __name__ == "__main__":
    inspect_database()