from app.services.chat import RAGService


def main():
    rag_service = RAGService()
    try:
      while True:
            query = input("You: ").strip()
            if not query:
                continue
            if query.lower() in {"exit", "quit", "bye"}:
                break

            result = rag_service.ask(query)
            print(f"AI: {result.answer}")

            if result.sources:
                print("Sources:")
                for source in result.sources:
                    print(f"  - File : {source.source}")
                    print(f"    Page : {source.page}")
                    print(f"    Score: {source.score}")

    except ValueError as e:
        print(f"Error: {e}")
    except (KeyboardInterrupt, EOFError):
        print()
    except Exception as e:
        print(f"Something went wrong: {e}")
    finally:
        rag_service.close()


if __name__ == "__main__":
    main()


# cd api
# uv run python -m app.cli
