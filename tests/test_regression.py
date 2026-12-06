import os
import tempfile
import unittest


class EngineRegressionTests(unittest.TestCase):
    def test_synonym_and_ingredient_extraction(self):
        import ai_barista_engine as engine

        vector = engine.ekstrak_fitur_vektor("kopi sachet, susu kental, coklat, es batu")
        self.assertGreater(vector[0], 0)
        self.assertGreater(vector[3], 0)
        self.assertGreater(vector[6], 0)
        self.assertGreater(vector[1], 0)

    def test_kaggle_decimal_parser(self):
        import ai_barista_engine as engine

        self.assertAlmostEqual(engine.parse_kaggle_number("1.647.058.824"), 1.647058824)
        self.assertAlmostEqual(engine.parse_kaggle_number("7"), 7.0)
        self.assertAlmostEqual(engine.parse_kaggle_number("14"), 14.0)

    def test_recommendation_includes_confidence_similarity_and_portion(self):
        import ai_barista_engine as engine

        recipe = engine.racik_resep_lokal(
            "kopi sachet, susu kental manis, es batu",
            "manis",
            porsi=2,
        )
        self.assertIn("confidence_ann", recipe)
        self.assertIn("skor_kemiripan_resep", recipe)
        self.assertEqual(recipe["porsi"], 2)
        self.assertIn("estimasi_nutrisi", recipe)
        self.assertIn("estimasi_biaya", recipe)

    def test_dangerous_ingredient_is_rejected(self):
        import ai_barista_engine as engine

        recipe = engine.racik_resep_lokal("sabun cair dan kopi", "manis")
        self.assertIn("error", recipe)


class AppRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls.temp_dir.name, "test.db")
        os.environ["BARISTA_DB_PATH"] = cls.db_path
        os.environ["FLASK_DEBUG"] = "0"
        import database
        import app

        cls.database = database
        cls.app = app.app
        cls.database.init_db()

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()
        os.environ.pop("BARISTA_DB_PATH", None)

    def setUp(self):
        self.client = self.app.test_client()

    def test_invalid_racik_payloads(self):
        response = self.client.post("/api/racik", json={"bahan": ""})
        self.assertEqual(response.status_code, 400)

        response = self.client.post(
            "/api/racik",
            json={"bahan": "kopi", "preferensi": "manis", "porsi": "dua"},
        )
        self.assertEqual(response.status_code, 400)

        response = self.client.post("/api/racik", data="not-json")
        self.assertIn(response.status_code, (400, 415))

    def test_delete_and_favorite_database_api(self):
        recipe_id = self.database.simpan_resep(
            "<script>alert(1)</script>",
            {
                "nama_menu": "Tes Aman",
                "deskripsi": "",
                "bahan": [],
                "langkah": [],
                "tips": "",
            },
        )
        response = self.client.patch(
            f"/api/riwayat/{recipe_id}/favorit",
            json={"favorit": True},
        )
        self.assertEqual(response.status_code, 200)

        response = self.client.delete(f"/api/riwayat/{recipe_id}")
        self.assertEqual(response.status_code, 200)


class FrontendSecurityTests(unittest.TestCase):
    def test_history_renderer_does_not_use_innerhtml_for_user_data(self):
        script_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "static", "script.js"
        )
        with open(script_path, "r", encoding="utf-8") as file:
            script = file.read()
        history_section = script[script.find("function renderRiwayat"): script.find("async function muatRiwayat")]
        self.assertNotIn("innerHTML", history_section)
        self.assertIn("textContent", history_section)


if __name__ == "__main__":
    unittest.main()
