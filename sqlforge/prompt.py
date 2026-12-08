"""The chat format shared by training rows and the eval.

A fixed system prompt is always sent: Ministral 3's hub template otherwise inserts a default system prompt that
states today's date, so the same row would render differently on another day.
"""

SYSTEM = (
    "You are an expert SQLite analyst. Given a database schema and a question, write ONE SQLite query that "
    "answers it. Select only the columns the question asks for, in the order it asks. Reply with the query in a "
    "```sql code block and nothing else."
)


def user_message(schema: str, question: str) -> str:
    return f"Database schema:\n{schema}\n\nQuestion: {question}"


def messages(item: dict, with_answer: bool = True) -> list:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(item["schema"], item["question"])}]
    if with_answer:
        msgs.append({"role": "assistant", "content": f"```sql\n{item['sql']};\n```"})
    return msgs
