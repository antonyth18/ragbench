# Gold questions: review sheet

48 questions in `questions.jsonl`, 12 per Act, written from the cleaned text in `docs/`
without running any pipeline or looking at retrieval results. Every quote is copied from
the document and occurs exactly once in it (checked by `ragbench validate`). No quote
comes from a Schedule, a footnote or a "[Repealed]"/"Omitted" placeholder.

Section numbers are those of the Act; "Expl." = Explanation, "Ill." = Illustration.

## Right to Information Act, 2005 (`rti_act_2005`)

| id | type | question | section(s) | why |
|---|---|---|---|---|
| rti01 | lexical | Under the RTI Act, within how many hours must information be provided when it concerns the life or liberty of a person? | 7(1) proviso | Question reuses "life or liberty"; answer "forty-eight hours" is stated once. |
| rti02 | lexical | Which Act was repealed by the Right to Information Act, 2005? | 31 | One-line section, shares "repealed"; early/late spread (last section). |
| rti03 | lexical | Under the RTI Act, what penalty per day can the Information Commission impose on a Public Information Officer, and what is the maximum total? | 20(1) | "penalty", "each day" match; the quote gives both amounts. |
| rti04 | paraphrase | When I ask a government office for information under the RTI Act, do I have to explain why I want it? | 6(2) | "explain why" vs "give any reason". |
| rti05 | paraphrase | If the government office does not answer my RTI application in time, do I still have to pay for the copies? | 7(6) | "does not answer in time / pay" vs "fails to comply with the time limits / free of charge". |
| rti06 | paraphrase | Can I get papers about events from more than two decades ago under the RTI Act, even if they would normally be withheld? | 8(3) | "two decades" vs "twenty years"; "withheld" vs exemption wording. |
| rti07 | paraphrase | In an RTI appeal, who has to show that refusing the information was justified? | 19(5) | "has to show / refusing" vs "onus to prove / denial". |
| rti08 | paraphrase | Can I use the RTI Act to get information from the Central Government's intelligence agencies about bribery or human rights abuse allegations? | 24(1) first proviso | "bribery" vs "corruption"; narrowed to Central agencies because 24(4) repeats the proviso for State agencies. |
| rti09 | definition | What does "third party" mean under the RTI Act? | 2(n) | Short definition clause. |
| rti10 | definition | What counts as a "record" under the RTI Act? | 2(i) | Whole clause (a)–(d) is needed for the answer. |
| rti11 | multi_section | Under the RTI Act, how long does a Public Information Officer have to reply to a request, and if there is no reply, how long do I then have to file a first appeal? | 7(1); 19(1) | Reply deadline in s.7, appeal deadline in s.19. |
| rti12 | multi_section | Under the RTI Act, when information about a third party is to be disclosed, how long does the third party get to object, and how long does it have to appeal an order to disclose? | 11(2); 19(2) | Representation period in s.11, third-party appeal period in s.19. |

## Consumer Protection Act, 2019 (`consumer_protection_2019`)

| id | type | question | section(s) | why |
|---|---|---|---|---|
| cpa01 | lexical | Under the Consumer Protection Act, 2019, up to what value of goods or services can the District Commission entertain complaints? | 34(1) | Shares "District Commission", "value of the goods or services"; answer "one crore rupees". |
| cpa02 | lexical | Under the Consumer Protection Act, 2019, for how long is the panel of mediators valid? | 75(3) | Shares "panel of mediators", "valid"; answer "five years". |
| cpa03 | lexical | Under the Consumer Protection Act, 2019, on whose complaint can a court take cognizance of offences under sections 88 and 89? | 92 | Shares "cognizance", "sections 88 and 89"; late section. |
| cpa04 | paraphrase | If I buy a machine only to earn my own living by working for myself, am I still protected as a consumer under the Consumer Protection Act, 2019? | 2(7) Expl. (a) | "earn my own living by working for myself" vs "livelihood, by means of self-employment". |
| cpa05 | paraphrase | How long after the problem arose can I still bring a consumer case under the Consumer Protection Act, 2019? | 69(1) | "problem arose / bring a case" vs "cause of action / admit a complaint". |
| cpa06 | paraphrase | Can a celebrity who appeared in a misleading ad escape a penalty under the Consumer Protection Act, 2019 by showing they checked the ad's claims? | 21(5) | "celebrity / checked" vs "endorser / due diligence to verify the veracity". |
| cpa07 | paraphrase | Under the Consumer Protection Act, 2019, what happens if the District Commission does not decide in time whether to accept my complaint? | 36(3) | "accept" vs "admissibility / deemed to have been admitted". |
| cpa08 | paraphrase | Can I sue the shop that sold me a product for injury if I had tampered with or changed the product? (Consumer Protection Act, 2019) | 87(1) | "shop / tampered with" vs "product seller / misused, altered, or modified". |
| cpa09 | definition | What are "spurious goods" under the Consumer Protection Act, 2019? | 2(43) | One-line definition. |
| cpa10 | definition | How does the Consumer Protection Act, 2019 define "direct selling"? | 2(13) | One-line definition. |
| cpa11 | multi_section | Under the Consumer Protection Act, 2019, how long do I have to appeal a District Commission order to the State Commission, and a State Commission order to the National Commission? | 41; 51(1) | Forty-five days in s.41, thirty days in s.51. |
| cpa12 | multi_section | Under the Consumer Protection Act, 2019, are things bought online covered, and can a consumer complaint be filed online? | 2(7) Expl. (b); 35(1) proviso | Online purchases in the definition of consumer; electronic filing in s.35. |

## Information Technology Act, 2000 (`it_act_2000`)

| id | type | question | section(s) | why |
|---|---|---|---|---|
| ita01 | lexical | Under the IT Act, what is the punishment for identity theft? | 66C | Heading term "identity theft"; quote is the whole (short) section body. |
| ita02 | lexical | Under the IT Act, what is the minimum rank of police officer who may investigate an offence? | 78 | Shares "police officer", "rank", "investigate"; answer "Inspector". |
| ita03 | lexical | Under the IT Act, up to what amount of claim for damage can an adjudicating officer decide? | 46(1A) | Shares "claim for damage", "adjudicat-"; answer "rupees five crore". |
| ita04 | paraphrase | Is an agreement made by exchanging emails invalid just because it was done online, under the IT Act? | 10A | "agreement / emails / invalid" vs "contract / electronic form / unenforceable". |
| ita05 | paraphrase | If a company is careless in safeguarding my private details stored on its computers and I suffer a loss as a result, does it have to pay me under the IT Act? | 43A | "company / careless / private details" vs "body corporate / negligent / sensitive personal data". |
| ita06 | paraphrase | As a general rule, is an online marketplace or web host responsible under the IT Act for content that other people upload to it? | 79(1) | "marketplace / web host / other people" vs "intermediary / third party information". |
| ita07 | paraphrase | Does the IT Act cover someone abroad who breaks into a computer that is in India? | 75(2) | "abroad / breaks into" vs "outside India / offence or contravention". |
| ita08 | paraphrase | Under the IT Act, if the secret key behind my digital signature is leaked, whom must I tell and how quickly? | 42(2) | "secret key / leaked / tell" vs "private key / compromised / communicate". |
| ita09 | definition | What is a "cyber cafe" under the IT Act? | 2(1)(na) | One-line definition. |
| ita10 | definition | How does the IT Act define "computer virus"? | 43 Expl. (iii) | A definition outside s.2, in the middle of the Act. |
| ita11 | multi_section | Under the IT Act, what is the punishment for dishonestly getting into someone's computer without the owner's permission? | 43(a); 66 | s.66 punishes "any act referred to in section 43"; s.43(a) says what that act is. |
| ita12 | multi_section | Under the IT Act, can a legal requirement that a document be in writing and signed be met by an electronic document? | 4; 5 | Writing is covered by s.4, signature by s.5. |

## Indian Contract Act, 1872 (`contract_act_1872`)

| id | type | question | section(s) | why |
|---|---|---|---|---|
| ica01 | lexical | Under the Indian Contract Act, is an agreement in restraint of marriage valid? | 26 | Shares "restraint of marriage"; one-sentence section. |
| ica02 | lexical | Under the Indian Contract Act, how much care must a bailee take of the goods bailed? | 151 | Shares "care", "bailee", "goods bailed". |
| ica03 | lexical | Under the Indian Contract Act, in what ways is an agency terminated? | 201 | Shares "agency", "terminated"; late section. |
| ica04 | paraphrase | Under the Indian Contract Act, if I post a letter saying yes to an offer, when does my yes count as communicated to the person who made the offer? | 4; 4 Ill. (b) | "saying yes / person who made the offer" vs "acceptance / proposer". The illustration answers the same question, so it is a second gold entry. |
| ica05 | paraphrase | Can a clause stop me from working in my own line of business after I leave a job? (Indian Contract Act) | 27 | "stop me from working in my line of business" vs "restrained from exercising a lawful profession, trade or business". |
| ica06 | paraphrase | Under the Indian Contract Act, what happens to a deal when, after it is signed, something happens that makes it impossible to carry out? | 56 (second para.) | "deal / signed / carry out" vs "contract / made / act". |
| ica07 | paraphrase | If I pawned my jewellery and cannot repay on time, can the lender sell it, and do I owe anything more if the sale fetches less than my debt? (Indian Contract Act) | 176 | "lender / fetches less" vs "pawnee / proceeds ... less than the amount due". |
| ica08 | paraphrase | Under the Indian Contract Act, if a lender gives the borrower extra time to repay without the guarantor agreeing, is the guarantor still bound? | 135 | "lender / borrower / guarantor" vs "creditor / principal debtor / surety". |
| ica09 | definition | What is a "pledge" under the Indian Contract Act? | 172 | One-sentence definition. |
| ica10 | definition | What is a voidable contract under the Indian Contract Act? | 2(i) | One-clause definition. |
| ica11 | multi_section | Under the Indian Contract Act, who is competent to contract, and when is a person of sound mind for that purpose? | 11; 12 | Competence in s.11, sound mind in s.12. |
| ica12 | multi_section | Under the Indian Contract Act, what compensation can the injured party claim for breach of contract when the contract names no sum, and when it names a sum payable on breach? | 73; 74 | Ordinary damages in s.73, stipulated sum in s.74. |

## Counts

| Act | lexical | paraphrase | definition | multi_section | total | gold passages |
|---|---|---|---|---|---|---|
| RTI Act, 2005 | 3 | 5 | 2 | 2 | 12 | 14 |
| Consumer Protection Act, 2019 | 3 | 5 | 2 | 2 | 12 | 14 |
| IT Act, 2000 | 3 | 5 | 2 | 2 | 12 | 14 |
| Indian Contract Act, 1872 | 3 | 5 | 2 | 2 | 12 | 15 |
| **Total** | **12** | **20** | **8** | **8** | **48** | **57** |

## Questions I was unsure about

- **ita06**: s.79(1) gives the general rule ("shall not be liable"), but it is subject to the
  conditions in 79(2) and the exceptions in 79(3). The question says "as a general rule",
  so 79(1) is the answer. A grader may still want 79(2)/(3).
- **rti06**: s.8(3) is "subject to" clauses (a), (c) and (i) of 8(1). The question says
  "normally be withheld", and the quote covers the main rule but not those carve-outs.
- **rti08**: the same proviso appears in s.24(1) (Central organisations) and s.24(4) (State
  organisations). I narrowed the question to Central agencies and started the quote with the
  end of 24(1) to make it unique. A reader who doesn't notice "Central Government's" could
  call 24(4) right.
- **rti11**: the first quote ("in any case within thirty days of the receipt of the request")
  is short. s.7(3)(a) also mentions "the period of thirty days" but only by reference, so I
  left it out.
- **ica04**: two gold entries in one section (the rule and Illustration (b)), because the
  illustration answers the question just as directly.
- **ica06**: Illustrations (b), (d) and (e) of s.56 show the rule but do not state it, so they
  are not gold.
- **ica07**: the quote is two adjacent sentences of s.176, as both are needed for the two-part
  answer. It is a paraphrase question, not a multi-section one.
- **ita02**: s.80(1) also names "not below the rank of a Inspector", but for entry, search and
  arrest, not investigation, so it is not gold.
- **cpa12**: "complaint may be filed electronically" is a proviso to s.35(1) (District
  Commission), and it is the only place the Act says so. The rule-making clause
  s.101(2)(p), "the manner of electronically filing complaint", refers back to it and says
  nothing about whether filing online is allowed, so it is not gold.
