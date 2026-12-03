"""
MongoDB Atlas 資料層
負責：使用者帳號（註冊 / 登入驗證）、歷史對話紀錄的存取
"""

import os
import hashlib
from datetime import datetime, timezone

import certifi
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError

_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_base_dir, ".env"))

MONGO_URI = os.getenv("MONGO_URI", "")
DB_NAME   = os.getenv("MONGO_DB_NAME", "law_rag_db")

_client = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        if not MONGO_URI:
            raise RuntimeError("尚未設定 MONGO_URI，請在 .env 中加入 MongoDB Atlas 連線字串。")
        _client = MongoClient(MONGO_URI, tlsCAFile=certifi.where())
    return _client


def get_db():
    return get_client()[DB_NAME]


def init_indexes():
    db = get_db()
    db.users.create_index("username", unique=True)
    db.chat_histories.create_index([("username", 1), ("updated_at", -1)])


# ==========================================
# 帳號模組
# ==========================================
def _hash_password(password: str, salt: str = None) -> tuple[str, str]:
    if salt is None:
        salt = os.urandom(16).hex()
    pw_hash = hashlib.sha256((password + salt).encode()).hexdigest()
    return pw_hash, salt


def register_user(username: str, password: str,
                   security_question: str = "", security_answer: str = "") -> tuple[bool, str]:
    pw_hash, salt = _hash_password(password)
    doc = {
        "username": username,
        "password_hash": f"{salt}:{pw_hash}",
        "created_at": datetime.now(timezone.utc),
    }
    if security_question and security_answer:
        ans_hash, ans_salt = _hash_password(security_answer.strip().lower())
        doc["security_question"] = security_question
        doc["security_answer_hash"] = f"{ans_salt}:{ans_hash}"
    db = get_db()
    try:
        db.users.insert_one(doc)
        return True, "註冊成功！"
    except DuplicateKeyError:
        return False, "帳號已存在"


def get_security_question(username: str) -> str | None:
    db = get_db()
    user = db.users.find_one({"username": username}, {"security_question": 1})
    if user is None:
        return None
    return user.get("security_question")


def reset_password(username: str, security_answer: str, new_password: str) -> tuple[bool, str]:
    db = get_db()
    user = db.users.find_one({"username": username})
    if user is None:
        return False, "帳號不存在"
    stored = user.get("security_answer_hash", "")
    if not stored:
        return False, "此帳號未設定密保問題"
    ans_salt, stored_hash = stored.split(":", 1)
    ans_hash, _ = _hash_password(security_answer.strip().lower(), ans_salt)
    if ans_hash != stored_hash:
        return False, "密保答案錯誤"
    pw_hash, pw_salt = _hash_password(new_password)
    db.users.update_one({"username": username}, {"$set": {"password_hash": f"{pw_salt}:{pw_hash}"}})
    return True, "密碼重設成功！"


def verify_user(username: str, password: str) -> tuple[bool, str]:
    db = get_db()
    user = db.users.find_one({"username": username})
    if user is None:
        return False, "帳號或密碼錯誤"
    salt, stored_hash = user["password_hash"].split(":", 1)
    pw_hash, _ = _hash_password(password, salt)
    if pw_hash != stored_hash:
        return False, "帳號或密碼錯誤"
    return True, user["username"]


# ==========================================
# 歷史對話模組
# 一筆文件 = 一個對話串 (chat)，以 username + chat_id 為鍵
# ==========================================
def _make_title(messages: list[dict], max_len: int = 18) -> str | None:
    """取第一則使用者訊息的前 max_len 個字當作對話標題。"""
    for m in messages:
        if m["role"] == "user":
            text = m["content"].strip().replace("\n", " ")
            return text if len(text) <= max_len else text[:max_len] + "…"
    return None


def save_chat(username: str, chat_id: str, messages: list[dict]):
    db = get_db()
    set_on_insert = {"created_at": datetime.now(timezone.utc)}
    title = _make_title(messages)
    if title:
        set_on_insert["title"] = title
    db.chat_histories.update_one(
        {"username": username, "chat_id": chat_id},
        {
            "$set": {"messages": messages, "updated_at": datetime.now(timezone.utc)},
            "$setOnInsert": set_on_insert,
        },
        upsert=True,
    )


def list_chats(username: str) -> list[dict]:
    """回傳該使用者所有對話的摘要（chat_id, title, updated_at），最新的在前。"""
    db = get_db()
    cursor = db.chat_histories.find(
        {"username": username},
        {"chat_id": 1, "title": 1, "updated_at": 1, "_id": 0},
    ).sort("updated_at", -1)
    return list(cursor)


def load_chat(username: str, chat_id: str) -> list[dict]:
    db = get_db()
    doc = db.chat_histories.find_one({"username": username, "chat_id": chat_id})
    return doc["messages"] if doc else []


# ==========================================
# DEMO_MODE：只看前台用，資料存在記憶體（重啟即消失），不連 MongoDB
# 啟用方式：DEMO_MODE=1 streamlit run Fronted/app.py
# ==========================================
if os.getenv("DEMO_MODE") == "1":
    _demo_users: dict = {}
    _demo_chats: dict = {}

    def init_indexes():
        pass

    def register_user(username, password, security_question="", security_answer=""):
        if username in _demo_users:
            return False, "帳號已存在"
        _demo_users[username] = password
        return True, "註冊成功！"

    def verify_user(username, password):
        # 測試模式：任何帳密都可登入
        return True, username

    def get_security_question(username):
        return "（測試模式）"

    def reset_password(username, security_answer, new_password):
        return True, "密碼重設成功！"

    def save_chat(username, chat_id, messages):
        _demo_chats[(username, chat_id)] = {
            "chat_id": chat_id,
            "title": _make_title(messages) or "新對話",
            "updated_at": datetime.now(timezone.utc),
            "messages": list(messages),
        }

    def list_chats(username):
        rows = [dict(v, messages=None) for (u, _), v in _demo_chats.items() if u == username]
        for r in rows:
            r.pop("messages")
        return sorted(rows, key=lambda r: r["updated_at"], reverse=True)

    def load_chat(username, chat_id):
        doc = _demo_chats.get((username, chat_id))
        return doc["messages"] if doc else []
