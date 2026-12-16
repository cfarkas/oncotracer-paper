"""Native DNA candidate classification and auditable evidence review flags.

The ranking and flags do not establish independent molecules or expressed fusions.
"""
import collections, csv, hashlib, html, json, os
from pathlib import Path

POLICY={
 'version':'fusion-report-score-v1', 'scale':'0-100 heuristic evidence ranking; not a probability or validation score',
 'unpenalized_score':'min(100, 20 * distinct split templates + 5 * distinct templates without split support)',
 'overlap_rule':'Templates supported by both split alignments and paired ends are counted once; pair-only contribution is total minus split templates',
 'discordant_pairs_only_cap':20, 'below_support_threshold_cap':10,
 'ambiguity_multiplier':0.25, 'ambiguous_score_cap':25,
 'missing_assignment_rule':'Unknown assignment status receives the same penalty as ambiguity and cannot be strong',
 'good_candidate_minimum_distinct_split_templates':4, 'good_candidate_minimum_score':80,
 'strong_candidate_minimum_distinct_split_templates':5, 'strong_candidate_minimum_score':80,
 'strong_candidate_requires_unambiguous_assignment':True,
 'strong_candidate_requires_split_supported_class':True,
 'strong_candidate_meaning':'Provisional read-evidence priority, not a confirmed fusion. Control comparison, breakpoint review, expression, reading frame and orthogonal validation remain separate.',
 'novelty_assessed':False,
}
SCORE_FIELDS=['unpenalized_score','ambiguity_penalty_factor','score','assignment_status','good_candidate','strong_candidate','report_label','score_method']

def assignment(value):
 if isinstance(value,bool):return 'ambiguous' if value else 'unambiguous'
 text=str(value).strip().lower()
 if text in ('true','1'):return 'ambiguous'
 if text in ('false','0'):return 'unambiguous'
 if text in ('','none','na','unknown'):return 'unknown'
 raise ValueError('Unrecognized ambiguous_gene_assignment value')

def score_event(row):
 split=int(row['split_templates']);pairs=int(row['discordant_pair_templates']);total=int(row['unique_templates'])
 if min(split,pairs,total)<0 or not max(split,pairs)<=total<=split+pairs:raise ValueError('Inconsistent distinct-template counts')
 state=assignment(row.get('ambiguous_gene_assignment',''));support=row['support_class']
 if support not in ('split_read_supported_candidate','discordant_pairs_only','below_support_threshold'):raise ValueError('Unknown evidence support class')
 base=min(100,20*split+5*(total-split))
 if support=='discordant_pairs_only':base=min(base,POLICY['discordant_pairs_only_cap'])
 if support=='below_support_threshold':base=min(base,POLICY['below_support_threshold_cap'])
 factor=POLICY['ambiguity_multiplier'] if state!='unambiguous' else 1.0
 score=round(min(base*factor,POLICY['ambiguous_score_cap']) if state!='unambiguous' else base,2)
 strong=(state=='unambiguous' and split>=POLICY['strong_candidate_minimum_distinct_split_templates'] and score>=POLICY['strong_candidate_minimum_score'] and support=='split_read_supported_candidate')
 good=(state=='unambiguous' and split>=POLICY['good_candidate_minimum_distinct_split_templates'] and score>=POLICY['good_candidate_minimum_score'] and support=='split_read_supported_candidate')
 label='strong_candidate' if strong else 'good_candidate' if good else 'ambiguous_low_confidence' if state=='ambiguous' else 'assignment_unknown_low_confidence' if state=='unknown' else 'pair_only_low_support' if support=='discordant_pairs_only' else 'below_support_threshold' if support=='below_support_threshold' else 'supported_candidate'
 return dict(row,unpenalized_score=base,ambiguity_penalty_factor=factor,score=score,assignment_status=state,good_candidate=good,strong_candidate=strong,report_label=label,score_method=POLICY['version'])

GEOMETRY_FIELDS=('alignment_start_a_1based','alignment_end_a_1based','alignment_start_b_1based','alignment_end_b_1based','alignment_strand_a','alignment_strand_b')
REVIEW_FIELDS=['study_included','distinct_split_alignment_geometries','maximum_templates_per_alignment_geometry','repeated_alignment_pattern','single_split_alignment_geometry','control_comparison_status','control_breakpoint_any_split_library_count','control_breakpoint_any_split_library_ids','control_breakpoint_supported_library_count','control_breakpoint_supported_library_ids','control_breakpoint_event_ids','review_flags','review_method']
REVIEW_POLICY={'version':'dna-fusion-review-v1','control_match':'same gene pair, chromosomes and breakend sides, combined coordinate span within control_match_window on each end; other library only','control_evidence':'any split template is flagged; support-class-qualified matches counted separately','repeated_alignment_pattern':'an identical tuple of split alignment starts, ends and strands occurs in two or more distinct (read group, read name) templates','single_geometry':'at least two split templates and only one distinct split alignment geometry','effect':'flags are retained alongside original scores and labels; no proven PCR duplication, somatic origin or expression is inferred','geometry_fields':list(GEOMETRY_FIELDS)}

def geometry_key(row):
    return tuple(str(row[k]) for k in GEOMETRY_FIELDS)

def breakpoint_key(row):
    return tuple(row[k] for k in ('gene_pair','chrom_a','side_a','chrom_b','side_b'))

def same_breakpoint(a,b,window=500):
    if breakpoint_key(a)!=breakpoint_key(b):return False
    return all(max(int(a[f'breakend_{s}_max_1based']),int(b[f'breakend_{s}_max_1based']))-min(int(a[f'breakend_{s}_min_1based']),int(b[f'breakend_{s}_min_1based']))<=window for s in 'ab')

def alignment_review(evidence):
    geometries=collections.defaultdict(set)
    for r in evidence:
        if r['evidence_type']=='split_read':geometries[geometry_key(r)].add((str(r['read_group']),str(r['read_name'])))
    maximum=max(map(len,geometries.values()),default=0)
    return {'distinct_split_alignment_geometries':len(geometries),'maximum_templates_per_alignment_geometry':maximum,'repeated_alignment_pattern':maximum>=2,'single_split_alignment_geometry':len(geometries)==1 and maximum>=2}

def annotate_event(event, geometry, controls, comparison_status, window=500):
    row=score_event(event)
    row.update(geometry)
    matches=[r for r in controls if r['library_id']!=row['library_id'] and int(r['split_templates'])>0 and same_breakpoint(row,r,window)]
    ids=sorted({r['library_id'] for r in matches})
    supported=sorted({r['library_id'] for r in matches if r['support_class']=='split_read_supported_candidate'})
    row.update(control_comparison_status=comparison_status,control_breakpoint_any_split_library_count=len(ids),control_breakpoint_any_split_library_ids=';'.join(ids),control_breakpoint_supported_library_count=len(supported),control_breakpoint_supported_library_ids=';'.join(supported),control_breakpoint_event_ids=';'.join(sorted({r['event_id'] for r in matches})),review_method=REVIEW_POLICY['version'])
    flags=[]
    if row['role']=='control':flags.append('CONTROL_SAMPLE')
    if ids:flags.append('CONTROL_BREAKPOINT_SPLIT_EVIDENCE')
    if row['repeated_alignment_pattern']:flags.append('REPEATED_SPLIT_ALIGNMENT_PATTERN')
    if row['single_split_alignment_geometry']:flags.append('SINGLE_SPLIT_ALIGNMENT_GEOMETRY')
    row['review_flags']=';'.join(flags)
    return row

def _rows(path):
    with Path(path).open(newline='') as f:yield from csv.DictReader(f)

def write_review_html(path,samples,candidates,context):
    e=lambda value:html.escape(str(value))
    good=sum(r['report_label']=='good_candidate' for r in candidates);strong=sum(r['report_label']=='strong_candidate' for r in candidates)
    head='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Supplementary Figure 1 — fusion screen</title><style>body{font:15px/1.5 system-ui;color:#000;background:white;margin:28px}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{border:1px solid #bbc3cb;padding:8px;text-align:left;vertical-align:top}th{background:#e4ebf3}tr[data-label="strong_candidate"]{background:#e3f3e8}tr[data-label="good_candidate"]{background:#edf4ff}.scroll{overflow:auto}input,select{font:inherit;padding:7px;margin:6px}p{max-width:1300px}</style><h1>Supplementary Figure 1: DNA fusion-candidate screen</h1>'''
    head+=f'<p><b>{good} good and {strong} strong candidate event clusters.</b> {len(samples)} libraries in this export. Cohort complete: {e(context["cohort_complete"])}.</p>'
    head+='<p>Good = four distinct split-supporting read templates; strong = at least five. Both require unambiguous assignment, split-supported class and heuristic score ≥80. The categories shown are mutually exclusive; the good_candidate Boolean includes the strong subset. Scores are rankings, not probabilities. These are provisional DNA rearrangement candidates; transcript expression, reading frame and biological significance are not established.</p>'
    head+=f'<p>Controls are compared by gene pair, chromosomes, breakend sides and a combined span ≤{context["control_match_window"]} bp on both ends. One split template in another control is flagged; threshold-supported control matches are counted separately. Control comparison: {e(context["control_comparison_status"])}. A missing or incomplete comparison does not establish absence in controls.</p>'
    head+='<p>Repeated alignment patterns mean the same split alignment start/end coordinates and strands occur in multiple read templates. Single-geometry events are flagged separately. These flags do not prove PCR duplication and do not remove evidence or change the support-based labels. Available controls are background libraries; matched-normal status is not established. Counts are per sequencing library, not independent patients.</p>'
    head+='<p><a href="good_fusion_candidates.csv">Good calls</a> · <a href="strong_fusion_candidates.csv">Strong calls</a> · <a href="sample_candidate_summary.csv">Per-sample summary</a> · <a href="candidate_read_evidence.csv">Good/strong read evidence</a> · <a href="sample_fusion_candidates.csv">All events and flags</a> · <a href="run_manifest.json">Provenance</a></p>'
    head+='<p><label>Search <input id="q" placeholder="Sample, gene or flag"></label><label>Label <select id="label"><option value="">Both</option><option value="good_candidate">Good</option><option value="strong_candidate">Strong</option></select></label><span id="n"></span></p>'
    sample_fields=['collection','sample','role','status','screen_assessment','good_candidate_count','strong_candidate_count','good_candidates','strong_candidates']
    head+='<h2>Per sample</h2><div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k.replace('_',' '))+'</th>' for k in sample_fields)+'</tr></thead><tbody>'
    for r in samples:head+='<tr class="sample">'+''.join('<td>'+e(r.get(k,''))+'</td>' for k in sample_fields)+'</tr>'
    head+='</tbody></table></div><h2>Good and strong candidates</h2><div class="scroll"><table><thead><tr>'
    event_fields=['library_id','gene_pair','report_label','split_templates','discordant_pair_templates','unique_templates','score','review_flags','distinct_split_alignment_geometries','maximum_templates_per_alignment_geometry','control_breakpoint_any_split_library_ids','control_breakpoint_supported_library_ids']
    head+=''.join('<th>'+e(k.replace('_',' '))+'</th>' for k in event_fields)+'</tr></thead><tbody>'
    for r in candidates:head+='<tr class="event" data-label="'+e(r['report_label'])+'">'+''.join('<td>'+e(r.get(k,''))+'</td>' for k in event_fields)+'</tr>'
    head+='''</tbody></table></div><script>function filter(){let q=document.getElementById('q').value.toLowerCase(),l=document.getElementById('label').value,n=0;document.querySelectorAll('tr.event,tr.sample').forEach(r=>{let ok=(!q||r.textContent.toLowerCase().includes(q))&&(!r.classList.contains('event')||!l||r.dataset.label===l);r.hidden=!ok;if(ok&&r.classList.contains('event'))n++});document.getElementById('n').textContent=n+' candidate events shown'}['q','label'].forEach(id=>document.getElementById(id).addEventListener('input',filter));filter();</script></html>'''
    Path(path).write_text(head)

def annotate_export(folder,cohort_complete,control_match_window=500,excluded_libraries=()):
    """Enrich the screen's own event table; preserve complete read evidence."""
    folder=Path(folder);events_path=folder/'sample_fusion_candidates.csv'
    statuses=list(_rows(folder/'sample_status.csv'))
    excluded_libraries=set(excluded_libraries)
    included_statuses=[r for r in statuses if r['library_id'] not in excluded_libraries]
    included_complete=bool(included_statuses) and all(r['status']=='complete' for r in included_statuses)
    completed={r['library_id'] for r in statuses if r['status']=='complete'}
    controls_available=[r for r in included_statuses if r['role']=='control' and r['status']=='complete' and int(r.get('primary_eligible_records') or 0)>0]
    comparison_status=('complete_with_controls' if included_complete else 'partial_with_controls') if controls_available else 'no_eligible_control_libraries'
    controls=collections.defaultdict(list);multiple_split=set();wanted=set()
    for r in _rows(events_path):
        if r['library_id'] not in completed:raise ValueError('Event from incomplete library')
        if r['role']=='control' and r['library_id'] not in excluded_libraries and int(r['split_templates'])>0:controls[breakpoint_key(r)].append(r)
        if int(r['split_templates'])>=2:multiple_split.add(r['event_id'])
        if r['library_id'] not in excluded_libraries and score_event(r)['good_candidate']:wanted.add(r['event_id'])
    # Only multi-template events need a repeated-pattern review; single-template
    # geometry counts are still measured for good/strong calls (all have >=4).
    geometries=collections.defaultdict(lambda:collections.defaultdict(set))
    evidence_path=folder/'fusion_evidence_complete.csv';selected_count=0
    with evidence_path.open(newline='') as incoming,(folder/'candidate_read_evidence.csv').open('w',newline='') as outgoing:
        reader=csv.DictReader(incoming);writer=csv.DictWriter(outgoing,fieldnames=reader.fieldnames);writer.writeheader()
        for r in reader:
            event=r['event_id']
            if event in wanted:writer.writerow(r);selected_count+=1
            if event in multiple_split and r['evidence_type']=='split_read':geometries[event][geometry_key(r)].add((r['read_group'],r['read_name']))
    candidates=[];label_counts=collections.Counter();flag_counts=collections.Counter();sample_counts=collections.defaultdict(collections.Counter);total=0
    extra=SCORE_FIELDS+REVIEW_FIELDS
    with events_path.open(newline='') as incoming,(folder/'sample_fusion_candidates.tmp.csv').open('w',newline='') as outgoing,(folder/'good_fusion_candidates.csv').open('w',newline='') as good_file,(folder/'strong_fusion_candidates.csv').open('w',newline='') as strong_file:
        reader=csv.DictReader(incoming);fields=[k for k in reader.fieldnames if k not in extra]+extra
        writer=csv.DictWriter(outgoing,fieldnames=fields);gw=csv.DictWriter(good_file,fieldnames=fields);sw=csv.DictWriter(strong_file,fieldnames=fields)
        for w in [writer,gw,sw]:w.writeheader()
        for r in reader:
            for key in extra:r.pop(key,None)
            event=r['event_id'];geometry=geometries.get(event,{})
            maximum=max(map(len,geometry.values()),default=0)
            if int(r['split_templates'])>=2:
                observed=set().union(*geometry.values()) if geometry else set()
                if len(observed)!=int(r['split_templates']):raise ValueError('Split-template evidence mismatch: '+event)
                review={'distinct_split_alignment_geometries':len(geometry),'maximum_templates_per_alignment_geometry':maximum,'repeated_alignment_pattern':maximum>=2,'single_split_alignment_geometry':len(geometry)==1 and maximum>=2}
            else:review={'distinct_split_alignment_geometries':'','maximum_templates_per_alignment_geometry':'','repeated_alignment_pattern':False,'single_split_alignment_geometry':False}
            row=annotate_event(r,review,controls.get(breakpoint_key(r),[]),comparison_status,control_match_window)
            row['study_included']=r['library_id'] not in excluded_libraries
            writer.writerow(row);total+=1;label_counts[row['report_label']]+=1;sample_counts[row['library_id']][row['report_label']]+=1
            if row['good_candidate'] and row['study_included']:
                candidates.append(row)
                for flag in row['review_flags'].split(';'):
                    if flag:flag_counts[flag]+=1
                (sw if row['strong_candidate'] else gw).writerow(row)
    (folder/'sample_fusion_candidates.tmp.csv').replace(events_path)
    candidates.sort(key=lambda r:(r['collection'],r['sample'],r['report_label']!='strong_candidate',-float(r['score']),r['gene_pair']))
    samples=[]
    for r in included_statuses:
        local=[c for c in candidates if c['library_id']==r['library_id']]
        row={k:r.get(k,'') for k in ['library_id','collection','sample','specimen_id','role','status','screen_assessment','primary_eligible_records']}
        for label in ['good','strong']:
            rr=[c for c in local if c['report_label']==label+'_candidate']
            row[label+'_candidate_count']=len(rr) if r['status']=='complete' and int(r.get('primary_eligible_records') or 0)>0 else ''
            row[label+'_candidates']='; '.join(c['gene_pair']+' (split='+str(c['split_templates'])+', score='+str(c['score'])+')' for c in rr)
        row['control_comparison_status']=comparison_status;samples.append(row)
    with (folder/'sample_candidate_summary.csv').open('w',newline='') as f:
        fields=list(samples[0]) if samples else ['library_id','good_candidate_count','strong_candidate_count']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(samples)
    context={'cohort_complete':included_complete,'raw_export_cohort_complete':cohort_complete,'included_libraries':len(included_statuses),'excluded_libraries':sorted(excluded_libraries),'control_match_window':control_match_window,'control_comparison_status':comparison_status,'control_libraries_evaluated':[r['library_id'] for r in controls_available],'score_policy':POLICY,'review_policy':REVIEW_POLICY,'label_counts':dict(label_counts),'good_or_strong_flag_counts':dict(flag_counts),'multi_template_event_count':len(multiple_split),'geometry_not_evaluated_rule':'Geometry fields are blank for events with fewer than two split templates; these cannot meet good/strong thresholds or show repeated split patterns across templates.','implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_review_html(folder/'fusion_candidates_classified.html',samples,candidates,context)
    (folder/'classification.json').write_text(json.dumps(context,indent=2)+'\n')
    counts={'sample_fusion_candidates.csv':total,'candidate_read_evidence.csv':selected_count,'good_fusion_candidates.csv':sum(r['report_label']=='good_candidate' for r in candidates),'strong_fusion_candidates.csv':sum(r['report_label']=='strong_candidate' for r in candidates),'sample_candidate_summary.csv':len(samples)}
    return counts,context
