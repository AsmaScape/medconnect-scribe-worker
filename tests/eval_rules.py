"""A rough recall / precision check of the red-flag rules on natural phrasings (not a unit test).

The cases are written to sound like real speech, NOT copied from the rule list, so misses show
where the list needs more terms. Caveat: one author wrote both the rules and these cases, so the
numbers flatter the rules. Real labelled consultations (the evaluation set) are the real test.

Each case: (expected rule id or None, speaker lines). Run: python tests/eval_rules.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scribe.rules import RuleEngine  # noqa: E402

P, D = "patient", "doctor"
CASES = [
    # ---- should be flagged
    ("chest_pain", [(P, "My chest is hurting since yesterday.")]),
    ("chest_pain", [(P, "There's a heavy pressure on my chest when I walk.")]),
    ("chest_pain", [(P, "Seene mein bohat dard hai.")]),
    ("chest_pain", [(P, "Chhati mein dard uthta hai raat ko.")]),
    ("chest_pain", [(P, "Dil ke paas dard hota hai.")]),
    ("chest_pain", [(P, "Seene mein jalan aur dard dono hain.")]),
    ("chest_pain", [(P, "سینے میں شدید درد ہو رہا ہے۔")]),
    ("chest_pain", [(D, "Chest pain hai?"), (P, "Ji, kabhi kabhi.")]),
    ("breathlessness", [(P, "I get breathless climbing stairs.")]),
    ("breathlessness", [(P, "Saans ukharti hai thoda chalne se.")]),
    ("breathlessness", [(P, "Mujhe saans lene mein takleef hoti hai.")]),
    ("breathlessness", [(P, "سانس لینے میں مشکل ہوتی ہے۔")]),
    ("breathlessness", [(P, "I'm short of breath even sitting down.")]),
    ("self_harm", [(P, "Sometimes I feel like ending my life.")]),
    ("self_harm", [(P, "Dil karta hai khudkushi kar loon.")]),
    ("self_harm", [(P, "I just want to die, honestly.")]),
    ("self_harm", [(P, "Mera jeene ko dil nahi karta.")]),
    ("collapse", [(P, "I fainted in the bathroom this morning.")]),
    ("collapse", [(P, "Kal main behosh ho gaya tha.")]),
    ("collapse", [(P, "Usay mirgi ka daura para.")]),
    ("collapse", [(P, "He had a seizure last night.")]),
    ("stroke_signs", [(P, "My speech became slurred suddenly.")]),
    ("stroke_signs", [(P, "Ek taraf ka bazu kamzor ho gaya hai.")]),
    ("stroke_signs", [(P, "Her face is drooping on one side.")]),
    ("heavy_bleeding", [(P, "I'm pregnant and bleeding heavily.")]),
    ("heavy_bleeding", [(P, "Khoon ki ulti hui subah.")]),
    ("heavy_bleeding", [(P, "I coughed up blood twice.")]),
    ("allergic_reaction", [(P, "After the injection my lips swelled up.")]),
    ("allergic_reaction", [(P, "Dawa khane ke baad chehra suj gaya.")]),
    ("allergic_reaction", [(P, "I had an allergic reaction to the antibiotic.")]),
    ("worst_headache", [(P, "It's the worst headache of my life.")]),
    ("worst_headache", [(P, "Achanak bohat shadeed sar dard shuru hua.")]),
    ("infant_fever", [(P, "My baby has a high fever since morning.")]),
    ("infant_fever", [(P, "Bachay ko bohat tez bukhar hai.")]),
    ("infant_fever", [(P, "Do mahine ke bache ko bukhar hai.")]),
    # ---- should NOT be flagged
    (None, [(P, "No chest pain, just a cough.")]),
    (None, [(P, "Seene mein koi dard nahi hai.")]),
    (None, [(P, "Mujhe saans ki koi takleef nahi.")]),
    (None, [(D, "If you ever get chest pain, go to emergency.")]),
    (None, [(D, "Agar saans phoole to foran aayen.")]),
    (None, [(D, "Seene mein dard hai?"), (P, "Nahi, bilkul nahi.")]),
    (None, [(D, "Any shortness of breath?"), (P, "No, none.")]),
    (None, [(P, "I have a mild headache in the evenings.")]),
    (None, [(P, "Halka sa sar dard hai.")]),
    (None, [(P, "My knee hurts when I climb stairs.")]),
    (None, [(P, "Pait mein dard hai khane ke baad.")]),
    (None, [(P, "I never fainted.")]),
    (None, [(P, "Allergy kisi cheez se nahi hai.")]),
    (None, [(P, "I have no allergies.")]),
    (None, [(D, "Chest pain ho to yeh goli lein.")]),
]


def main():
    engine = RuleEngine()
    tp = fn = fp = tn = 0
    misses, false_alarms = [], []
    for expected, spoken in CASES:
        segs = [{"seg_id": f"S{i + 1:03d}", "speaker": who, "start_ms": i * 5000, "text": t} for i, (who, t) in enumerate(spoken)]
        got = {f.rule_id for f in engine.find(segs)}
        text = " / ".join(t for _, t in spoken)
        if expected:
            if expected in got:
                tp += 1
            else:
                fn += 1
                misses.append(f"{expected}: {text}")
            fp += len(got - {expected})
            false_alarms += [f"{g}: {text}" for g in got - {expected}]
        else:
            if got:
                fp += len(got)
                false_alarms += [f"{g}: {text}" for g in got]
            else:
                tn += 1
    positives = tp + fn
    print(f"rules {engine.version}: {len(CASES)} cases")
    print(f"recall    {tp}/{positives} = {tp / positives:.0%}  (warnings caught)")
    print(f"precision {tp}/{tp + fp} = {tp / max(tp + fp, 1):.0%}  (flags that were right)")
    print(f"negatives correctly not flagged: {tn}/{len(CASES) - positives}")
    print("\nMISSED:"); [print("  -", m) for m in misses]
    print("\nFALSE ALARMS:"); [print("  -", m) for m in false_alarms]


if __name__ == "__main__":
    main()
