
import sqlite3
from datetime import datetime

DATABASE_NAME = "classroom.db"


def get_connection():
    conn = sqlite3.connect(DATABASE_NAME)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# Create all database tables
def create_tables():
    conn = get_connection()
    cursor = conn.cursor()

    # Store lecture transcripts
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS lectures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            transcript TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    # Store generated summaries
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lecture_id INTEGER NOT NULL,
            summary TEXT NOT NULL,
            FOREIGN KEY (lecture_id) REFERENCES lectures(id)
                ON DELETE CASCADE
        )
    """)

    # Store extracted keywords
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS keywords (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lecture_id INTEGER NOT NULL,
            keyword TEXT NOT NULL,
            explanation TEXT,
            FOREIGN KEY (lecture_id) REFERENCES lectures(id)
                ON DELETE CASCADE
        )
    """)

    # Store chatbot questions and answers
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lecture_id INTEGER NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (lecture_id) REFERENCES lectures(id)
                ON DELETE CASCADE
        )
    """)

    conn.commit()
    conn.close()

    print("Database tables created successfully!")


# Save a new lecture, its summary and keywords
def save_lecture(title, transcript, summary, keywords):
    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("""
            INSERT INTO lectures (title, transcript, created_at)
            VALUES (?, ?, ?)
        """, (title, transcript, datetime.now().isoformat()))

        lecture_id = cursor.lastrowid

        cursor.execute("""
            INSERT INTO summaries (lecture_id, summary)
            VALUES (?, ?)
        """, (lecture_id, summary))

        for keyword in keywords:
            cursor.execute("""
                INSERT INTO keywords (lecture_id, keyword)
                VALUES (?, ?)
            """, (lecture_id, keyword))

        conn.commit()
        return lecture_id

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# Retrieve all saved lectures
def get_all_lectures():
    conn = get_connection()

    lectures = conn.execute("""
        SELECT
            l.id,
            l.title,
            l.created_at,
            s.summary
        FROM lectures l
        LEFT JOIN summaries s ON l.id = s.lecture_id
        ORDER BY l.id DESC
    """).fetchall()

    conn.close()
    return [dict(row) for row in lectures]


# Retrieve one complete lecture
def get_lecture(lecture_id):
    conn = get_connection()

    lecture = conn.execute("""
        SELECT * FROM lectures WHERE id = ?
    """, (lecture_id,)).fetchone()

    if lecture is None:
        conn.close()
        return None

    summary = conn.execute("""
        SELECT summary FROM summaries WHERE lecture_id = ?
    """, (lecture_id,)).fetchone()

    keywords = conn.execute("""
        SELECT keyword, explanation
        FROM keywords
        WHERE lecture_id = ?
    """, (lecture_id,)).fetchall()

    result = {
        "lecture": dict(lecture),
        "summary": summary["summary"] if summary else "",
        "keywords": [dict(row) for row in keywords]
    }

    conn.close()
    return result


# Save chatbot conversation
def save_chat(lecture_id, question, answer):
    conn = get_connection()

    conn.execute("""
        INSERT INTO chat_history
        (lecture_id, question, answer, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        lecture_id,
        question,
        answer,
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()


# Delete a saved lecture
def delete_lecture(lecture_id):
    conn = get_connection()
    conn.execute("PRAGMA foreign_keys = ON")

    cursor = conn.execute(
        "DELETE FROM lectures WHERE id = ?",
        (lecture_id,)
    )

    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()

    return deleted
def get_chat_history(lecture_id):
    conn = get_connection()

    chats = conn.execute("""
        SELECT question, answer, created_at
        FROM chat_history
        WHERE lecture_id = ?
        ORDER BY id ASC
    """, (lecture_id,)).fetchall()

    conn.close()

    return [dict(row) for row in chats]
