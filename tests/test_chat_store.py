import json
import tempfile
import unittest
from pathlib import Path

from agent import chat_store


class ChatStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_dir = chat_store.CHATS_DIR
        chat_store.CHATS_DIR = Path(self.temp_dir.name)

    def tearDown(self):
        chat_store.CHATS_DIR = self.original_dir
        self.temp_dir.cleanup()

    def test_chat_lifecycle_and_auto_title(self):
        chat = chat_store.create_chat()
        saved = chat_store.append_messages(chat["id"], [
            {"role": "user", "content": "  A useful   test conversation  "},
            {"role": "assistant", "content": "Response"},
        ])

        self.assertEqual(saved["title"], "A useful test conversation")
        self.assertEqual(len(chat_store.list_chats()), 1)
        self.assertEqual(chat_store.get_chat(chat["id"])["messages"], saved["messages"])
        self.assertEqual(chat_store.rename_chat(chat["id"], "Renamed")["title"], "Renamed")
        self.assertTrue(chat_store.delete_chat(chat["id"]))
        self.assertIsNone(chat_store.get_chat(chat["id"]))

    def test_invalid_ids_and_messages_are_rejected(self):
        with self.assertRaises(ValueError):
            chat_store.get_chat("../outside")

        chat = chat_store.create_chat()
        with self.assertRaises(ValueError):
            chat_store.append_messages(chat["id"], [{"role": "system", "content": "x"}])

    def test_corrupt_chat_is_reported(self):
        chat = chat_store.create_chat()
        chat_store._path(chat["id"]).write_text("{", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unable to read chat"):
            chat_store.get_chat(chat["id"])

    def test_invalid_saved_message_shape_is_rejected(self):
        chat = chat_store.create_chat()
        chat["messages"] = [{"role": "tool", "content": "not a chat message"}]
        chat_store._path(chat["id"]).write_text(
            json.dumps(chat), encoding="utf-8"
        )

        with self.assertRaisesRegex(ValueError, "invalid messages"):
            chat_store.get_chat(chat["id"])


if __name__ == "__main__":
    unittest.main()
