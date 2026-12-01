# Error analysis — misclassified test messages

Threshold: 0.31. Sorted by distance from the decision boundary (most confident errors first). Numbers and emails are masked; the source corpus is a public research dataset. The model made only 5 errors, so every error is listed.

| # | True | Predicted | P(spam) | Length (chars) | Message |
|---|---|---|---|---|---|
| 1 | ham | spam | 0.9416 | 27 | Is toshiba portege m100 gd? |
| 2 | spam | ham | 0.0026 | 137 | Hi this is Amy, we will be sending you a free phone number in a couple of days, which will give you an access to all the adult parties... |
| 3 | spam | ham | 0.0188 | 154 | SMS. ac JSco: Energy is high, but u may not know where 2channel it. 2day ur leadership skills r strong. Psychic? Reply ANS w/question. End? Reply END JSCO |
| 4 | spam | ham | 0.0514 | 152 | Babe: U want me dont u baby! Im nasty and have a thing 4 filthyguys. Fancy a rude time with a sexy bitch. How about we go slo n hard! Txt XXX SLO(4msgs) |
| 5 | spam | ham | 0.0939 | 64 | Welcome! Please reply with your AGE and GENDER to begin. e.g 24M |

Total test errors: 5 (1 false positives, 4 false negatives) out of 516 messages.

## Observed patterns

The model made **only 5 errors on 516 test messages**, so all 5 are listed rather
than padding the list with examples from other splits.

1. **Conversational or polite framing defeats keyword cues.** The adult-service
   spam ("Hi this is Amy...", "Babe: U want me...") reads like a personal text
   and lacks classic markers such as "prize", "winner", or a URL. The model
   scores it as ham.
2. **Obfuscated short-code jargon.** "SMS. ac JSco ... Reply ANS w/question"
   contains no currency amount, URL, or prize vocabulary; the token pattern is
   unusual and the model has too few similar training examples to generalise.
3. **Very short, ambiguous text.** "Is toshiba portege m100 gd?" is a 27-character
   product question with no context. It is the single false positive, at
   P(spam)=0.94 — a reminder that short messages carry little signal either way.
4. **Onboarding-style prompts.** "Welcome! Please reply with your AGE and GENDER"
   looks like a legitimate registration flow, not an obvious scam.
5. **Truncation is not the cause here.** Every error is far below 128 tokens
   (27–154 characters), so these are genuine model/domain limitations, not
   lost text.

The conservative threshold (0.31, chosen to keep false positives ≤ 2% on
validation) means the model only flags high-confidence spam. On test this
produced 1 false positive and 4 false negatives — the intended tradeoff when a
blocked OTP costs more than a missed ad.
