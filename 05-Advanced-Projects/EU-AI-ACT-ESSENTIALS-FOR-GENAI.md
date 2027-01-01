# EU AI Act Essentials for GenAI Engineers

> **Not legal advice.** This is a study summary for engineers, checked on January 2, 2027 against official EU sources. Ask a qualified adviser about a specific product. Laws and guidance change; recheck the linked sources before relying on a date.

The EU AI Act is [Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng). It regulates AI systems according to the risks of their use, and it separately regulates general-purpose AI models. The **Digital Omnibus on AI**, in force since July 27, 2026, amended it, mainly by moving the high-risk deadlines ([European Commission overview](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai)).

## 1. Who is covered
- A **provider** develops an AI system or model, or has it developed, and places it on the market or puts it into service under its own name or trademark.
- A **deployer** uses an AI system under its own authority in a professional context. Personal, non-professional use is excluded.
- Being outside the EU does not necessarily put you outside the Act. For example, providers in other countries are covered when the output of their AI system is used in the EU ([Commission transparency FAQ](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act)).
- One company can have several roles. An Indian startup that builds a support chatbot on a third-party model and sells it under its own name is the provider of that chatbot, while the model company is the provider of the underlying model.

## 2. Risk tiers
Classification depends mainly on the **intended purpose** of the system. The same model can power a low-risk writing assistant or a high-risk CV screening tool.

| Tier | Examples | What it means |
|------|----------|---------------|
| Unacceptable risk (prohibited, Article 5) | Harmful manipulation; exploiting vulnerabilities; social scoring; certain individual crime-risk predictions; untargeted scraping for facial recognition databases; emotion recognition at work or in education; biometric categorisation to infer protected traits; most real-time remote biometric identification by law enforcement in public spaces; generating non-consensual intimate content or child sexual abuse material | Must not be built or used for these purposes. Some prohibitions have narrow exceptions, such as medical or safety uses of emotion recognition. |
| High risk | Safety components of regulated products (Annex I); sensitive uses listed in Annex III, such as recruitment, education, credit scoring, critical infrastructure, law enforcement, migration and justice | Risk management, data quality, technical documentation, logging, information for deployers, human oversight, accuracy, robustness and cybersecurity |
| Transparency risk (often called limited risk) | Chatbots and agents that interact with people; systems generating synthetic text, images, audio or video; deepfakes | Disclosure and labelling duties under Article 50 |
| Minimal or no risk | Spam filters, AI in video games | No additional tier-specific obligations; general duties such as AI literacy and other laws can still apply |

These categories can overlap. A high-risk recruitment chatbot must still tell users that they are talking to AI.

### Transparency duties for GenAI (Article 50)
- **Providers** of systems that interact directly with people must make sure people know they are interacting with AI, unless that is obvious.
- **Providers** of systems that generate synthetic audio, images, video or text must mark the output in a machine-readable format so it can be detected as AI-generated, as far as technically feasible.
- **Deployers** must inform people exposed to emotion recognition or biometric categorisation systems.
- **Deployers** must disclose deepfakes, and label AI-generated text published to inform the public on matters of public interest unless it underwent human review or editorial control.
- Content generated before August 2, 2026 does not need retroactive labelling ([Article 50](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50), [transparency FAQ](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act)).

## 3. General-purpose AI (GPAI) models
A GPAI model can perform a wide range of tasks and can be built into many downstream systems. GPAI rules are a separate track from the system risk tiers ([Commission GPAI FAQ](https://digital-strategy.ec.europa.eu/en/faqs/guidelines-obligations-general-purpose-ai-providers)).

**All GPAI model providers (Article 53)** must:
- maintain technical documentation for the AI Office;
- give information to downstream providers that integrate the model, so they understand its capabilities and limits;
- put in place a policy to comply with EU copyright law, including respecting rights reservations;
- publish a sufficiently detailed summary of the training content.

Providers established outside the EU also generally need an authorised representative in the EU.

**Open-source exemption:** a model released under a genuinely free and open-source licence, with its weights, architecture and usage information public, can be exempt from the two documentation duties and the representative requirement. Copyright and the training-content summary still apply. The exemption does not apply to models with systemic risk.

**GPAI with systemic risk (Articles 51 and 55):** a model is presumed to have high-impact capabilities if its cumulative training compute exceeds 10^25^ FLOP. The Commission can also designate a model with equivalent capabilities or impact. These providers must also evaluate models, including adversarial testing; assess and mitigate systemic risks; report serious incidents; and protect the model and its infrastructure against cyber threats.

**Downstream developers:** calling a hosted model API or doing ordinary fine-tuning does not usually make you a GPAI provider. The Commission's indicative guideline is that a modifier becomes the provider of a new GPAI model only when the modification uses more than one-third of the original training compute. You remain responsible for the **system** you build.

The [GPAI Code of Practice](https://digital-strategy.ec.europa.eu/en/policies/contents-code-gpai) is a voluntary way to demonstrate compliance, covering transparency, copyright, and safety and security.

## 4. Application dates as of January 2027
Source: [AI Act Service Desk timeline](https://ai-act-service-desk.ec.europa.eu/en/ai-act/eu-ai-act-implementation-timeline), which includes the Digital Omnibus amendments.

| Date | What applies | Status in January 2027 |
|------|--------------|------------------------|
| August 1, 2024 | AI Act entered into force | Done |
| February 2, 2025 | General provisions, including definitions and AI literacy, and the original prohibited practices | Applies |
| August 2, 2025 | GPAI obligations, governance and designation of national authorities | Applies |
| July 27, 2026 | Digital Omnibus on AI entered into force | Done |
| August 2, 2026 | General application, including most remaining rules and Article 50 transparency; enforcement at national and EU level | Applies |
| December 2, 2026 | New prohibition on AI generating non-consensual intimate content or child sexual abuse material; end of the Article 50(2) transition for generative systems already on the market before August 2, 2026 | Applies |
| August 2, 2027 | Each Member State should have at least one AI regulatory sandbox; providers of GPAI models placed on the market before August 2, 2025 must comply | Upcoming |
| December 2, 2027 | High-risk obligations for Annex III use cases | Upcoming |
| August 2, 2028 | High-risk obligations for AI embedded in regulated products covered by Annex I | Upcoming |

The legacy GPAI date comes from the [Commission's GPAI guidelines](https://digital-strategy.ec.europa.eu/en/policies/guidelines-gpai-providers). Older material may still say that high-risk rules started in August 2026. The omnibus delayed only the high-risk schedule: transparency rules were not generally delayed.

Other omnibus changes include stronger central oversight by the AI Office, extending some simplified documentation rules from small and medium-sized enterprises to small mid-cap companies, and more access to regulatory sandboxes. Article 4 now asks providers and deployers to take measures to **support the development of AI literacy**; it does not require them to guarantee a specific literacy level for any individual ([Article 4](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-4)).

**Penalties:** fines can reach 35 million euro or 7% of worldwide annual turnover for prohibited practices, and 15 million euro or 3% for many other obligations ([Article 99](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-99)).

## 5. Practical compliance checklist
- [ ] **Inventory:** list every AI feature, model, provider, dataset and region where it is offered or used, and record your role for each.
- [ ] **Classify:** write down the intended purpose. Check prohibited practices first, then Annex I and Annex III, then transparency duties. Reassess when the use changes.
- [ ] **Vendor records:** keep model cards, provider documentation, terms on data retention and training, and training-content summaries. Plan what happens if a model is replaced or retired.
- [ ] **Disclosure:** tell users at the first interaction that they are communicating with AI, including for voice and agent interfaces.
- [ ] **Content marking:** preserve or add machine-readable provenance, such as metadata or watermarks, and label deepfakes and relevant public-interest text.
- [ ] **Data and privacy:** record data sources and licences, minimize personal data, and check GDPR separately. See [PII protection](../IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal).
- [ ] **Testing:** evaluate accuracy, bias, robustness and security on representative data, including prompt injection. See [LLM security](../04-Agents-and-LangGraph/LLM-SECURITY-OWASP-AND-BROWSER-AGENTS.md).
- [ ] **Human oversight:** define who can review, override or stop the system, and make those controls actually work.
- [ ] **Logs and documentation:** keep versioned records of models, prompts, evaluations and relevant events, with retention and access limits.
- [ ] **Monitoring and incidents:** monitor after release and define how serious incidents are detected, escalated and reported.
- [ ] **AI literacy:** train the people who build and operate the system according to their role.
- [ ] **Roadmap:** if the system is high-risk, schedule conformity work well before December 2027 or August 2028.

## Practice
1. Classify three sample products: a summarizer for your own notes, a customer-facing chatbot, and an assistant that ranks job applicants.
2. For one project in this repository, record your role and complete the checklist.
3. Compare a stored model response and an exported transcript to see whether any provenance marking survives.

## Important Questions
See [IMPORTANT-QUESTIONS.md → GenAI App Projects & Deployment](../IMPORTANT-QUESTIONS.md#eu-ai-act-for-genai-engineers).

**Back to:** [05-Advanced-Projects](README.md)
