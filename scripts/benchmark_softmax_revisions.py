"""Run the attention/Softmax revision benchmark with its original CLI."""

if __package__:
    from .benchmark_transformer_revisions import main
else:
    from benchmark_transformer_revisions import main


if __name__ == "__main__":
    main()
