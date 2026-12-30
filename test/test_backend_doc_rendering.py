import unittest

from docs.tools.gen_backend_boilerplate import render_overview, render_readme_matrix


def recipe(order, modality):
    return {
        "order": order,
        "display_name": f"Backend {order}",
        "modality": modality,
        "support": [
            {
                "backend": "cpu",
                "tier": "core",
                "format": "native",
                "os": ["linux"],
                "devices": [{"device": "cpu", "families": []}],
                "device_summary": "CPU",
            }
        ],
    }


class BackendDocRenderingTest(unittest.TestCase):
    def test_modalities_have_independent_unbounded_row_groups(self):
        recipes = {
            "first": recipe(0, "Text generation"),
            "second": recipe(1, "Text generation"),
            "third": recipe(2, "Text-to-speech"),
        }
        html = render_readme_matrix(recipes)
        self.assertEqual(html.count("<tbody>"), 2)
        self.assertEqual(html.count('rowspan="0"'), 2)
        self.assertEqual(html.count("</tbody>"), 2)
        self.assertLess(html.index("<code>second</code>"), html.index("</tbody>"))
        self.assertGreater(html.index("<code>third</code>"), html.index("</tbody>"))

    def test_overview_follows_descriptor_order(self):
        rendered = render_overview(
            {
                "alphabetical": recipe(1, "Text generation"),
                "last": recipe(0, "Text generation"),
            }
        )
        self.assertLess(rendered.index("`last`"), rendered.index("`alphabetical`"))


if __name__ == "__main__":
    unittest.main()
