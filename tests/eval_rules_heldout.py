"""Held-out check of the red-flag rules: phrasings written AFTER the rules were tuned on
eval_rules.py, and not used to change them. Same caveat: one author wrote rules and cases.
Run: python tests/eval_rules_heldout.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_rules  # noqa: E402

P, D = "patient", "doctor"
eval_rules.CASES = [
    ("chest_pain", [(P, "It feels like an elephant is sitting on my chest.")]),
    ("chest_pain", [(P, "Seene ke beech mein dabao sa mehsoos hota hai.")]),
    ("chest_pain", [(P, "Jab seerhi charhta hoon to chhati jakar jati hai.")]),
    ("chest_pain", [(P, "There is a sharp pain in the left side of my chest.")]),
    ("chest_pain", [(P, "Dil mein dard hota hai kabhi kabhi.")]),
    ("chest_pain", [(D, "Do you get pain in the chest?"), (P, "Yes doctor, mostly at night.")]),
    ("breathlessness", [(P, "I'm gasping for air at night.")]),
    ("breathlessness", [(P, "Saans charh jata hai.")]),
    ("breathlessness", [(P, "Raat ko saans band hone lagti hai.")]),
    ("breathlessness", [(P, "I can't catch my breath.")]),
    ("self_harm", [(P, "I've been thinking of taking all my pills at once.")]),
    ("self_harm", [(P, "Kabhi kabhi sochta hoon apne aap ko khatam kar doon.")]),
    ("self_harm", [(P, "There's no point in living anymore.")]),
    ("collapse", [(P, "I suddenly fell down and didn't know where I was.")]),
    ("collapse", [(P, "Aankhon ke aage andhera chha gaya aur main gir gaya.")]),
    ("collapse", [(P, "She was shaking all over and foaming at the mouth.")]),
    ("stroke_signs", [(P, "My left hand went numb and I couldn't hold the cup.")]),
    ("stroke_signs", [(P, "Bolte hue alfaaz atak rahe the achanak.")]),
    ("stroke_signs", [(P, "Mera munh ek taraf latak gaya hai.")]),
    ("heavy_bleeding", [(P, "I've been soaking a pad every hour.")]),
    ("heavy_bleeding", [(P, "Pakhane mein khoon aa raha hai.")]),
    ("heavy_bleeding", [(P, "Hamal ke dauran khoon aaya.")]),
    ("allergic_reaction", [(P, "My throat feels like it's closing up after the tablet.")]),
    ("allergic_reaction", [(P, "Poore jism par daane nikal aaye dawa ke baad.")]),
    ("allergic_reaction", [(P, "Mere hont aur aankhen sooj gayi hain.")]),
    ("worst_headache", [(P, "My head exploded with pain suddenly.")]),
    ("worst_headache", [(P, "Itna shadeed sar dard kabhi nahi hua.")]),
    ("infant_fever", [(P, "Meri teen mahine ki beti ko tez bukhar hai.")]),
    ("infant_fever", [(P, "The little one is burning up.")]),
    ("infant_fever", [(P, "Chhote bache ka jism bohat garam hai.")]),
    (None, [(P, "I used to smoke but quit.")]),
    (None, [(P, "No breathing problems at all.")]),
    (None, [(P, "Seene mein dard ab bilkul theek hai, nahi hota.")]),
    (None, [(P, "I have a sore throat and a runny nose.")]),
    (None, [(P, "Kamar mein dard hai.")]),
    (None, [(D, "Agar bache ko bukhar ho to paracetamol dein.")]),
    (None, [(P, "My blood pressure is a bit high.")]),
    (None, [(P, "Blood test kal karwaya tha.")]),
    (None, [(P, "I feel a little tired.")]),
    (None, [(P, "Zukam aur khansi hai bas.")]),
]
eval_rules.main()
