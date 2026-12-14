# Features

One page per feature: what it does, why, how it works, where the code is, how to
switch it off, and what the eval said.

**Adding a feature?** Copy [TEMPLATE.md](./TEMPLATE.md) to `<feature-name>.md` and add it below.

| Feature | Default | One line |
|---|---|---|
| [Search (sqlite-vec)](./search.md) | vector | Closest chunks, found inside SQLite |
| [Query rewriting](./query-rewriting.md) | off | Model adds more specific search queries |
| [Reranking](./reranking.md) | on (`qwen2.5:7b`) | Model re-orders the shortlist, best 8 kept |
| [Streaming answers](./streaming.md) | on | Answer appears word by word |
| [Citation checker](./citation-checker.md) | on | Underlines sentences their source doesn't back up |
| [Feedback buttons](./feedback.md) | on | 👍 / 👎, bad answers become eval questions |
| [Ask-only page](./ask-only-page.md) | on | No list of every entry on the page |
| [Eval](./eval.md) | – | Measures retrieval and answers |

How it all fits together: [DATA_FLOW.md](../../DATA_FLOW.md).
