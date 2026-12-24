# Travel Assistant Skeleton

Simplified outline inspired by the Codebasics Travel Assistant assignment (`Assignment_Travel_Assistant` in bode_casics_aigen).

## Goal
A multi-step agent that helps plan a trip: search flights/hotels (mocked), check weather, suggest itinerary, and optionally request human approval for bookings.

## Suggested Tools

- `search_flights(origin, destination, date)` — returns mock options
- `search_hotels(city, check_in, check_out)` — returns mock options
- `get_weather(city, date)` — returns forecast
- `book_trip(...)` — requires HITL approval

## Architecture Notes

- Use LangGraph with tools + optional interrupt on booking.
- Can be extended with MCP if external services are involved.
- Wrap with a simple FastAPI or Chainlit UI for demo.

## Next steps

1. Implement the mock tools.
2. Build a LangGraph agent that chains them.
3. Add memory so the conversation remembers preferences.
4. Add HITL for any booking action.
5. Compare with the original assignment notebooks in bode_casics_aigen for domain details.

Prefer the production patterns (FastAPI + Docker + evaluation) from the agentic learning path for a portfolio version.
