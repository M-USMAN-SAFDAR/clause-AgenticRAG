import sys

from app.services.agent import ClauseAgent


def main() -> None:
    print("Clause Agent — type 'exit' to quit\n")

    try:
        agent = ClauseAgent()
    except RuntimeError as e:
        print(f"Startup error: {e}")
        print("Make sure you've run ingestion first:")
        print("  uv run python -c \"from app.services.ingestion import ingest; ingest()\"")
        sys.exit(1)

    # Each session gets its own thread_id so memory is isolated per run
    thread_id = "session-1"

    try:
        while True:
            query = input("You: ").strip()
            if not query:
                continue
            if query.lower() in {"exit", "quit", "bye"}:
                print("Goodbye!")
                break

            print("AI: ", end="", flush=True)
            for chunk in agent.ask_stream(query, thread_id=thread_id):
                print(chunk, end="", flush=True)
            print()  # newline after full response

    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
    except Exception as e:
        print(f"\nSomething went wrong: {e}")
    finally:
        agent.close()


if __name__ == "__main__":
    main()

# cd api
# uv run python -m app.services.agent_cli
