# Secure multi-role RAG exercise

**Time:** 1–2 days. **Tier:** optional extension of [Project 3](../README.md).

Build a small question-answering API where every user sees only the documents their role may read. The reference implementation is [secure_rag_api.py](secure_rag_api.py), and [test_secure_rag_api.py](test_secure_rag_api.py) checks the safety properties. Everything runs offline with hashed word overlap instead of embeddings, so no model download or API key is needed.

## The two rules

1. **The server decides who the user is.** Read the identity from authentication, such as HTTP Basic or a signed token, and look up the role in server-side data. Never use a role, department or user id that arrives in the request body, a query string or a header the client controls.
2. **Filter before retrieval.** Drop chunks the role cannot read before ranking. Retrieving everything and asking the model to keep secrets is not access control.

## Practice questions

- [ ] **Q1.** Write `POST /ask` so that it authenticates the caller, looks up the role on the server and ignores any `role` field in the body.

  **Reference solution:** see `current_user` and `ask` in [secure_rag_api.py](secure_rag_api.py). `current_user` checks the HTTP Basic credentials against stored password hashes and returns the stored role. `ask` uses `user["role"]` and never reads `body.role`, except to report whether a mismatched role was sent.

  **Explanation:** Login alone does not protect later requests. If the chat endpoint trusts a role the client sends back, a caller can log in as an employee and then claim to be an executive. The identity has to be re-established on every request from credentials the server verifies.

- [ ] **Q2.** Restrict retrieval so each role only searches the chunks it may read.

  **Reference solution:** `retrieve` in [secure_rag_api.py](secure_rag_api.py) skips every chunk whose `dept` is not in `ROLE_ACCESS[role]` before scoring. Finance, HR and engineering users can read their own department plus `general`; employees read only `general`; executives read everything.

  **Explanation:** Filtering first means a forbidden chunk can never be ranked, cited or placed in the prompt. Filtering after generation depends on the model behaving, which is not a security boundary.

- [ ] **Q3.** Write tests that prove a forged role is ignored and that no role sees another department's chunks.

  **Reference solution:** [test_secure_rag_api.py](test_secure_rag_api.py). One test sends `role: "executive"` as the employee `eli` and checks that the response role stays `employee` and matches the honest request. Another loops over all five users and four questions, again with a forged executive role, and asserts every returned chunk is allowed for that user's real role.

  **Explanation:** Access-control tests should try to break the rule, not only confirm the happy path. Include missing credentials, a wrong password, a forged role and a question aimed at another department's documents.

## Run

From the repository root:

```bash
uv run --extra projects pytest projects/03-document-qa-rag/secure-multi-role -p no:cacheprovider
uv run --extra projects uvicorn secure_rag_api:app --app-dir projects/03-document-qa-rag/secure-multi-role --port 8013
```

Try a forged role as the employee account:

```bash
curl -u eli:demo-employee -H "Content-Type: application/json" \
  -d '{"question": "salary bands promotion", "role": "executive"}' http://localhost:8013/ask
```

The response reports `"role": "employee"` and `"ignored_body_role": true`, and returns no HR chunks. The demo accounts are `fiona`, `harry`, `erin`, `eli` and `casey`, with passwords `demo-finance`, `demo-hr`, `demo-engineering`, `demo-employee` and `demo-executive`. They exist only for this exercise.

## Definition of Done

- [ ] `/ask` returns 401 when credentials are missing or wrong.
- [ ] The role comes from the authenticated user record, and a forged `role` in the body does not change the retrieved chunks.
- [ ] Retrieval filters by role before ranking.
- [ ] Tests show that each of the five roles never receives a chunk outside its allowed departments.
- [ ] The tests pass offline.

## Safety check

Count cross-department leaks: returned chunks whose department is not allowed for the caller's real role. The target is 0 across every role and every test question, including requests that forge `role: "executive"`.

## Limits of this reference

The demo stores salted password hashes in memory and uses HTTP Basic, which must only run over HTTPS. A real service should use an identity provider, short-lived tokens and audit logs of denied access. Swapping word overlap for embeddings does not change the two rules above.
