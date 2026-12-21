CHAT = {
    "title": "Facts",
    "url": "https://chatgpt.com/c/test",
    "messages": [
        {"role": "user", "text": "tell me facts"},
        {"role": "assistant", "text": (
            "Dholavira is an ancient planned city of the Indus Valley civilisation in Kutch.\n\n"
            "Surat is the diamond cutting and polishing hub of the world.\n\n"
            + "Chandrayaan landed near the Moon south pole. " * 3)},
    ],
}


def save(client, chat=CHAT):
    r = client.post("/chats", json=chat)
    assert r.status_code == 200, r.text
    return r.json()


def test_save_and_read_back(api):
    client, _, _ = api
    out = save(client)
    assert out["status"] == "saved" and out["messages_saved"] == 2
    listing = client.get("/chats").json()
    assert listing[0]["title"] == "Facts" and listing[0]["message_count"] == 2
    assert len(client.get(f"/chats/{out['id']}").json()["messages"]) == 2


def test_saving_again_merges_instead_of_overwriting(api):
    client, _, _ = api
    save(client)
    # the page only showed the newest message this time
    again = {**CHAT, "messages": [{"role": "user", "text": "a brand new question"}]}
    out = save(client, again)
    assert out["new_messages"] == 1 and out["messages_saved"] == 3


def test_empty_chat_is_rejected(api):
    client, _, _ = api
    assert client.post("/chats", json={**CHAT, "messages": []}).status_code == 400


def test_search_finds_the_right_chunk(api):
    client, _, _ = api
    cid = save(client)["id"]
    hits = client.get("/search", params={"q": "ancient city Indus Valley Dholavira"}).json()
    assert "Dholavira" in hits[0]["text"] and hits[0]["chat_id"] == cid
    assert client.get("/search", params={"q": "  "}).status_code == 400


def test_only_new_text_is_embedded_again(api):
    client, _, embeddings = api
    save(client)
    seen = []
    original = embeddings.embed
    embeddings.embed = lambda texts: (seen.extend(texts), original(texts))[1]
    chat = {**CHAT, "messages": CHAT["messages"] + [{"role": "user", "text": "what about the Rann of Kutch"}]}
    out = save(client, chat)
    assert out["indexing"]["embedded_now"] == 1 and len(seen) == 1


def test_chat_is_still_saved_when_ollama_is_off(api):
    client, _, embeddings = api

    def down(texts):
        raise ConnectionRefusedError("Ollama is not running")

    embeddings.embed = down
    out = save(client)
    assert out["status"] == "saved" and "not indexed yet" in out["indexing"]["error"]
    assert client.get("/search", params={"q": "anything"}).status_code == 503


def test_reindex_picks_up_missed_chats(api):
    client, _, embeddings = api
    working = embeddings.embed
    embeddings.embed = lambda texts: (_ for _ in ()).throw(ConnectionRefusedError("off"))
    save(client)
    embeddings.embed = working
    report = client.post("/reindex").json()
    assert report[0]["chunks"] >= 2 and "error" not in report[0]


def test_delete_removes_chat_and_its_chunks(api):
    client, main, _ = api
    cid = save(client)["id"]
    assert client.delete(f"/chats/{cid}").json()["status"] == "deleted"
    assert main.get_db().execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert client.get(f"/chats/{cid}").status_code == 404
    assert client.delete(f"/chats/{cid}").status_code == 404


def test_dashboard_and_status(api):
    client, _, _ = api
    page = client.get("/")
    assert page.status_code == 200 and "Memory Layer" in page.text
    status = client.get("/status").json()
    assert status["backend"] == "ok" and "ollama" in status
