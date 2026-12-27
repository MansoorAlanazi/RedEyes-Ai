import sqlite3
from pathlib import Path
import numpy as np

DB_PATH = Path("data/redeyes.db")


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # يسمح بقراءة الأعمدة بالاسم مثل row["full_name"]
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS subjects (
                person_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                age INTEGER,
                appearance_desc TEXT,
                distinctive_marks TEXT,
                contact_number TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reference_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id TEXT NOT NULL,
                image_path TEXT NOT NULL,
                embedding BLOB NOT NULL,
                FOREIGN KEY (person_id) REFERENCES subjects (person_id)
            )
        """)
        conn.commit()


def add_subject(
    person_id: str,
    full_name: str,
    age: int,
    appearance_desc: str,
    distinctive_marks: str,
    contact_number: str,
    db_path: Path = DB_PATH,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO subjects
            (person_id, full_name, age, appearance_desc, distinctive_marks, contact_number)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (person_id, full_name, age, appearance_desc, distinctive_marks, contact_number),
        )
        conn.commit()


def add_reference_embedding(
    person_id: str,
    image_path: str,
    embedding: np.ndarray,
    db_path: Path = DB_PATH,
) -> None:
    vec = np.asarray(embedding, dtype=np.float32).flatten()
    # تطبيع المتجه (L2 Normalize) حتى يصبح حساب Cosine Similarity مجرد ضرب نقطي سريع
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO reference_embeddings (person_id, image_path, embedding)
            VALUES (?, ?, ?)
            """,
            (person_id, str(image_path), vec.tobytes()),
        )
        conn.commit()


def load_all_references(db_path: Path = DB_PATH) -> list[dict]:
    """تحميل جميع الصور المرجعية ومتجهاتها مرة واحدة عند بدء التشغيل."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT person_id, image_path, embedding FROM reference_embeddings"
        ).fetchall()

    refs = []
    for row in rows:
        refs.append({
            "person_id": row["person_id"],
            "image_path": row["image_path"],
            "embedding": np.frombuffer(row["embedding"], dtype=np.float32),
        })
    return refs


def get_subject_by_id(person_id: str, db_path: Path = DB_PATH) -> dict | None:
    """استعلام واحد عن بيانات الشخصية (يُستدعى مرة لكل مسار وليس كل إطار)."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM subjects WHERE person_id = ?",
            (person_id,),
        ).fetchone()
    return dict(row) if row else None


if __name__ == "__main__":
    init_db()
    print(f"Database initialized OK at: {DB_PATH}")