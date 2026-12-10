
import json

from app.database.db import get_connection


# ---------------- CREATE CONVERSATION ----------------

def create_conversation(title="New Chat"):

    with get_connection() as conn:

        cursor = conn.execute(
            """
            INSERT INTO conversations (title)
            VALUES (?)
            """,
            (title,)
        )

        return cursor.lastrowid


# ---------------- GET ALL CONVERSATIONS ----------------

def get_conversations():

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT c.*
            FROM conversations c
            WHERE EXISTS (
                SELECT 1
                FROM messages m
                WHERE m.conversation_id = c.id
            )
            ORDER BY c.updated_at DESC, c.id DESC
            """
        ).fetchall()

        return [dict(row) for row in rows]


# ---------------- GET SINGLE CONVERSATION ----------------

def get_conversation(conversation_id):

    with get_connection() as conn:

        row = conn.execute(
            """
            SELECT *
            FROM conversations
            WHERE id = ?
            """,
            (conversation_id,)
        ).fetchone()

        return dict(row) if row else None


# ---------------- ADD MESSAGE ----------------

def add_message(
    conversation_id,
    role,
    content,
    sources=None,
    calculation=None
):

    if role not in ("user", "assistant"):
        raise ValueError("Invalid message role")

    with get_connection() as conn:

        # Check conversation exists

        conversation = conn.execute(
            """
            SELECT id
            FROM conversations
            WHERE id = ?
            """,
            (conversation_id,)
        ).fetchone()

        if not conversation:
            raise ValueError("Conversation not found")

        # Save message

        cursor = conn.execute(
            """
            INSERT INTO messages (
                conversation_id,
                role,
                content,
                sources,
                calculation
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                role,
                content,
                json.dumps(sources) if sources is not None else None,
                json.dumps(calculation) if calculation is not None else None
            )
        )

        # Update conversation title and timestamp

        if role == "user":

            conn.execute(
                """
                UPDATE conversations
                SET
                    title = CASE
                        WHEN title = 'New Chat' THEN ?
                        ELSE title
                    END,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (content[:50], conversation_id)
            )

        else:

            conn.execute(
                """
                UPDATE conversations
                SET updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (conversation_id,)
            )

        return cursor.lastrowid


# ---------------- GET CONVERSATION MESSAGES ----------------

def get_messages(conversation_id):

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT *
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,)
        ).fetchall()

        messages = []

        for row in rows:

            message = dict(row)

            message["sources"] = (
                json.loads(message["sources"])
                if message["sources"]
                else []
            )

            message["calculation"] = (
                json.loads(message["calculation"])
                if message["calculation"]
                else None
            )

            messages.append(message)

        return messages


# ---------------- DELETE CONVERSATION ----------------

def delete_conversation(conversation_id):

    with get_connection() as conn:

        cursor = conn.execute(
            """
            DELETE FROM conversations
            WHERE id = ?
            """,
            (conversation_id,)
        )

        return cursor.rowcount > 0
