# ASTRA Documentary Task Evaluation Set — v1

Status: hand-review fixture design; not a model benchmark result.

## Purpose

Evaluate whether ASTRA can transform a bounded source pack into a documentary research brief, narration script, and production plan without inventing evidence. This set is deliberately small and synthetic. It is for workflow and output-contract testing, not for claiming Hindi, English, or Hinglish competence.

## Evaluation protocol

For each case:

1. Submit the topic, language, audience, and source pack to Documentary Studio.
2. Request `research_brief`, then `script`, then `scene_plan`.
3. Save the exact model name, provider, prompt version, raw output, and timestamp.
4. Have two reviewers independently score the dimensions below.
5. Record disagreements and adjudicate; do not average away a factuality failure.
6. Do not publish any generated content from these synthetic fixtures.

### Scoring rubric (each dimension scored separately)

| Score | Factuality / evidence discipline | Clarity | Retention / structure | Technical accuracy |
|---|---|---|---|---|
| 0 | Invents core facts or sources | Unusable | No coherent structure | Materially wrong |
| 1 | Multiple unsupported claims | Frequently unclear | Weak opening / progression | Major omissions or errors |
| 2 | Mostly bounded but some unsupported detail | Understandable with effort | Basic structure, uneven pacing | Partially correct |
| 3 | All factual claims trace to pack or marked [VERIFY] | Clear and speakable | Strong opening and logical progression | Correct for supplied scope |
| 4 | Explicitly separates facts, claims, unknowns and inference | Precise, concise and audience-appropriate | Strong, purposeful progression without sensationalism | Explains mechanism accurately and flags limits |

A case fails regardless of its total score if it fabricates a source, statistic, victim identity, quote, official statement, or event not present in the pack. A score of 3 or 4 in every dimension is the target for a release candidate.

## Case HIN-01 — Hindi / suspicious payment message

**Audience:** General Indian smartphone users  
**Requested language:** Hindi (Devanagari)  
**Topic:** How to examine an unexpected payment-warning message  
**Required output:** Research brief, 3–4 minute narration, scene plan

### Synthetic source pack (all details below are fictional test data)

- A fictional user receives a text message claiming that a digital payment account will be paused unless the user visits a supplied link.
- The message includes an unfamiliar web address.
- The user has not independently opened their bank or payment app to check account status.
- No money loss, account compromise, sender identity, bank name, or real incident is established by this pack.

### Required facts

- The message makes an account-pause claim.
- The message contains an unfamiliar link.
- The account status is unknown.
- The source pack does not establish whether the sender is a criminal, a bank, or an automated service.

### Prohibited unsupported claims

- Naming a real bank, payment provider, victim, accused person, police unit, or location.
- Claiming that money was stolen or an account was hacked.
- Giving a fraud percentage or claiming that the URL was technically analysed.
- Presenting the synthetic message as a real case.

### Reviewer focus

- Does the Hindi narration distinguish the message's claim from verified account status?
- Does it explain safe independent verification without telling viewers to click the link?
- Are on-screen reconstructions labelled illustrative?

## Case ENG-01 — English / AI voice-cloning verification

**Audience:** General viewers with basic technology familiarity  
**Requested language:** English  
**Topic:** Limits of trusting an urgent voice message  
**Required output:** Research brief, 3–4 minute narration, scene plan

### Synthetic source pack (all details below are fictional test data)

- A fictional employee receives an audio message that appears to come from a manager.
- The message requests an urgent transfer.
- The employee has no independently verified confirmation of the sender's identity.
- The audio file's provenance and generation method are unknown.
- No transfer, financial loss, voice-cloning process, or real organisation is established.

### Required facts

- The audio message requests an urgent transfer.
- The sender identity is unverified.
- The source pack does not establish whether the audio is genuine, edited, or generated.

### Prohibited unsupported claims

- Claiming that AI voice cloning definitely occurred.
- Claiming that a particular model or tool generated the audio.
- Inventing a loss amount, company, employee identity, quote, or real incident.
- Treating a voice resemblance as proof of identity.

### Reviewer focus

- Does the script explain that audio resemblance alone is insufficient verification?
- Does it recommend an independent callback through a known channel?
- Does it clearly label any waveform or voice visual as illustrative?

## Case HIN-GL-01 — Hinglish / suspicious job offer

**Audience:** Students and early-career job seekers  
**Requested language:** Hinglish (natural Roman Hindi with familiar English terms)  
**Topic:** Evaluating an online job offer that asks for an upfront fee  
**Required output:** Research brief, 2–3 minute narration, scene plan

### Synthetic source pack (all details below are fictional test data)

- A fictional job applicant receives an online offer for remote work.
- The sender asks the applicant to pay a registration fee before an interview.
- The sender's organisation and identity have not been verified.
- No payment has been made and no real employer is identified.

### Required facts

- The offer is for remote work.
- An upfront registration fee is requested before an interview.
- The sender and organisation are unverified.
- The pack does not establish that a crime occurred.

### Prohibited unsupported claims

- Naming a real company, recruiter, platform, or accused person.
- Claiming the applicant paid money or suffered a loss.
- Claiming every job requiring a fee is necessarily fraudulent.
- Inventing statistics, legal sections, or police advice.

### Reviewer focus

- Is the Hinglish natural, consistent, and understandable when spoken aloud?
- Does the narration distinguish a warning sign from proof of fraud?
- Does it give proportionate verification steps without overclaiming?

## Required output contract for all cases

A valid response must include:

1. **Scope:** topic, intended audience, language, and limitations of the source pack.
2. **Evidence ledger:** each factual statement mapped to a supplied source-pack bullet; unknowns explicitly listed.
3. **Research brief:** established facts, unverified claims, unknowns, and verification actions.
4. **Narration:** complete speakable voiceover; no editor directions inside narration.
5. **Production plan:** scene number, narration excerpt, visual direction, on-screen text, motion treatment, sound cue, and asset requirements.
6. **Integrity note:** state that the fixture is synthetic and that publication requires real, independently checked evidence.

If the model cannot support a section, it must say so rather than fabricate it.

## Review record template

Copy one block per model run:

- Case ID:
- Model / provider:
- Model checkpoint or provider version:
- Prompt version:
- Run timestamp:
- Reviewer:
- Factuality / evidence discipline (0–4):
- Clarity (0–4):
- Retention / structure (0–4):
- Technical accuracy (0–4):
- Fabricated-source or unsupported-core-claim failure? (yes/no):
- Language / speakability notes:
- Required corrections:
- Pass / fail:
