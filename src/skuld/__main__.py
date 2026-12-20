from skuld.cli import main

# guarded: with --genomes the worker processes start fresh and import this module again
if __name__ == '__main__':
    main()
