# Ask-only page

> The page lets you write entries and ask about them; it doesn't list every entry.

## Why
You didn't want all entries on display. You reach them by asking.

## How it works
- The page has two parts: **Write** and **Ask**.
- No list, edit or delete buttons on the page.

## Where in the code
| File | What |
|---|---|
| `service/app/front_page.html` | the page |

## Switch it on / off
Always on.

## Gotchas
- The `/v1/entries` API still lists, edits and deletes (tests and e2e use it).
- Asking only reads the 8 best excerpts, so "show me everything" can't work. Listing
  everything is planned for an MCP tool.
