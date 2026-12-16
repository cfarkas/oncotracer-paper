import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import discover_additional_references as discovery

class DiscoveryRecoveryTests(unittest.TestCase):
    def test_large_json_batch_is_split_and_all_identifiers_are_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            def response(endpoint, params):
                ids=params['id'].split(',')
                if len(ids)>1:return {'eutilsresult':{'ERROR':'Input XML cannot be transformed to JSON. the max size is 10MB'}}
                return {'result':{'uids':ids,ids[0]:{'accession':'GSE'+ids[0]}}}
            events,errors=[],[]
            with patch.object(discovery,'request',side_effect=response):
                rows=discovery.summaries(['1','2','3'],Path(tmp),'0',events,errors)
            self.assertEqual(set(rows),{'1','2','3'});self.assertEqual(errors,[])
            with patch.object(discovery,'request') as network:
                again=discovery.summaries(['1','2','3'],Path(tmp),'0',[],[])
            network.assert_not_called();self.assertEqual(rows,again)

    def test_large_single_record_uses_public_xml_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            def response(endpoint,params):
                if params['retmode']=='json':return {'eutilsresult':{'ERROR':'the max size is 10MB'}}
                return '<eSummaryResult><DocSum><Id>1</Id><Item Name="Accession">GSE1</Item><Item Name="title">Reference</Item><Item Name="n_samples">40000</Item></DocSum></eSummaryResult>'
            events,errors=[],[]
            with patch.object(discovery,'request',side_effect=response):
                rows=discovery.summaries(['1'],Path(tmp),'0',events,errors)
            self.assertEqual(rows['1']['Accession'],'GSE1');self.assertEqual(errors,[])

    def test_failed_request_is_visible_and_successful_retry_is_possible(self):
        with tempfile.TemporaryDirectory() as tmp:
            errors=[]
            with patch.object(discovery,'request',side_effect=TimeoutError('temporary source outage')):
                rows=discovery.summaries(['1'],Path(tmp),'0',[],errors)
            self.assertEqual(rows,{});self.assertEqual(errors[0]['uids'],['1'])
            with patch.object(discovery,'request',return_value={'result':{'uids':['1'],'1':{'accession':'GSE1'}}}):
                rows=discovery.summaries(['1'],Path(tmp),'0',[],[])
            self.assertEqual(rows['1']['accession'],'GSE1')

if __name__=='__main__':unittest.main()
