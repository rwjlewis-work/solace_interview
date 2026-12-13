import unittest

from utils.phi import mask_entry_state, mask_text


class EntryMaskingTests(unittest.TestCase):
    def test_masks_question_and_keeps_record_key(self):
        out = mask_entry_state({
            "question": "Pt Walter Ingersoll, DOB 11/02/1948 (chart NH-1042): current anticoagulant?",
            "patient_id": "NH-1042",
        })
        self.assertIn("[NAME]", out["question"])
        self.assertIn("[DOB]", out["question"])
        self.assertIn("NH-1042", out["question"])
        self.assertNotIn("Ingersoll", out["question"])
        self.assertIn("name", out["masked"])
        self.assertIn("dob", out["masked"])

    def test_masks_chat_messages(self):
        out = mask_entry_state({
            "messages": [{"role": "user", "content": "Call Mr. Ingersoll at 555-123-4567 about NH-1042"}],
        })
        content = out["messages"][0]["content"]
        self.assertIn("[NAME]", content)
        self.assertIn("[PHONE]", content)
        self.assertIn("NH-1042", content)
        self.assertNotIn("Ingersoll", content)

    def test_mask_text_is_the_shared_implementation(self):
        masked, kinds = mask_text("DOB 11/02/1948")
        self.assertEqual(masked, mask_entry_state({"question": "DOB 11/02/1948"})["question"])
        self.assertIn("dob", kinds)


if __name__ == "__main__":
    unittest.main()
