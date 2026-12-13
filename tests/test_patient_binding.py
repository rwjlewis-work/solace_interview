import unittest
from types import SimpleNamespace
from unittest.mock import patch

from chart_qa_graph import _scoped_patient_id, lookup_structured_record, make_search_tool
from utils.retrieval import IMPROVED_V1


def _runtime(patient_id=None):
    context = None if patient_id is None else {"patient_id": patient_id}
    return SimpleNamespace(context=context)


class ScopedPatientIdTests(unittest.TestCase):
    def test_bind_uses_session_id_not_tool_argument(self):
        pid, err = _scoped_patient_id(_runtime("NH-1042"), "NH-1028", bind_patient=True)
        self.assertIsNone(err)
        self.assertEqual("NH-1042", pid)

    def test_bind_fails_closed_when_session_id_absent(self):
        pid, err = _scoped_patient_id(_runtime(None), "NH-1028", bind_patient=True)
        self.assertIsNone(pid)
        self.assertIn("no authenticated session patient ID", err)
        self.assertIn("Refusing", err)

    def test_bind_fails_closed_on_blank_session_id(self):
        pid, err = _scoped_patient_id(_runtime("  "), "NH-1028", bind_patient=True)
        self.assertIsNone(pid)
        self.assertIn("Refusing", err)

    def test_unbound_allows_tool_argument(self):
        pid, err = _scoped_patient_id(_runtime(None), "NH-1028", bind_patient=False)
        self.assertIsNone(err)
        self.assertEqual("NH-1028", pid)


class ToolBindingTests(unittest.TestCase):
    def test_search_fails_closed_without_session_patient(self):
        search = make_search_tool(IMPROVED_V1)
        out = search.func("current anticoagulant", patient_id="NH-1028", runtime=_runtime(None))
        self.assertIn("Refusing to query another chart", out)

    def test_search_binds_to_session_patient_not_tool_argument(self):
        search = make_search_tool(IMPROVED_V1)
        with patch("chart_qa_graph.retrieve", return_value=[]) as retrieve:
            with patch("chart_qa_graph.format_docs", return_value="ok"):
                out = search.func("anticoagulant", patient_id="NH-1028", runtime=_runtime("NH-1042"))
        self.assertEqual("ok", out)
        self.assertEqual("NH-1042", retrieve.call_args.args[1])
        retrieve.assert_called_once()

    def test_lookup_fails_closed_without_session_patient(self):
        out = lookup_structured_record.func(
            "NH-1028", "MedicationStatement", contains="Thrombelix", runtime=_runtime(None)
        )
        self.assertIn("Refusing to query another chart", out)

    def test_lookup_uses_session_patient_not_tool_argument(self):
        out = lookup_structured_record.func(
            "NH-1028", "MedicationStatement", contains="Thrombelix", runtime=_runtime("NH-1042")
        )
        self.assertIn("NH-1042", out)
        self.assertIn("Thrombelix", out)
        self.assertNotIn("Refusing", out)

    def test_lookup_does_not_return_another_patients_record(self):
        out = lookup_structured_record.func(
            "NH-1042", "MedicationStatement", contains="Thrombelix", runtime=_runtime("NH-1028")
        )
        self.assertIn("No MedicationStatement entries for NH-1028", out)
        self.assertNotIn("fhir/NH-1042", out)
        self.assertNotIn("[source:", out)


if __name__ == "__main__":
    unittest.main()
