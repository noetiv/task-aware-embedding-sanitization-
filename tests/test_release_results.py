"""Standard-library checks of the public paper evidence and its consolidation."""
import unittest,csv,json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
ROOT=Path(__file__).resolve().parents[1]
def rows(name):
    with (ROOT/'results'/name).open() as h:return list(csv.DictReader(h))
class ReleaseResultsTests(unittest.TestCase):
    def test_recommendation_and_healthlens(self):
        rec=next(r for r in rows('movielens_adult.csv') if r['condition']=='full_framework')
        self.assertAlmostEqual(float(rec['ridge_aligned_linkage_rate']),2/1500)
        self.assertAlmostEqual(float(rec['ndcg_at_k']),.7323666636172353)
        health=next(r for r in rows('healthlens.csv') if r['condition']=='full_framework')
        self.assertAlmostEqual(float(health['accuracy']),.395349)
    def test_selection_failures_are_explicit(self):
        data=[r for r in rows('cardiolens_1000_summary.csv') if r['condition']=='selected_full_framework']
        self.assertEqual(len(data),12)
        failures=[r for r in data if r['status']=='no_eligible_validation_configuration']
        self.assertEqual(len(failures),4)
        self.assertTrue(all(not r['balanced_accuracy'] for r in failures))
        winners=json.loads((ROOT/'results/cardiolens_1000_winners.json').read_text())
        self.assertEqual(sum(v is not None for v in winners.values()),8)
    def test_detail_table_inventory(self):
        inventory=json.loads((ROOT/'results/TABLE_INVENTORY.json').read_text())
        for table in inventory:
            data=rows(table['table']);self.assertEqual(len(data),table['rows'])
            self.assertEqual(len({r['source_file'] for r in data}),table['source_tables'])
            self.assertTrue(all(r['source_run']=='ae6e29b13390f660e5b5' for r in data))
if __name__=='__main__':unittest.main()
