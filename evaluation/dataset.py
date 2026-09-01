# Store the evaluation questions and the
# information that should be present in
# the retrieved context.
#
# This is NOT the LLM's generated answer.
#
# It represents the expected/reference
# information for evaluation.


EVALUATION_DATASET = [

    {
        "question": "What documents are required for a home loan?",

        "reference": (
            "Applicants generally need identity proof, "
            "address proof, income documents, salary slips, "
            "and bank statements."
        )
    },


    {
        "question": "Does a home loan require a good credit history?",

        "reference": (
            "A good credit history is considered an important "
            "part of home loan assessment."
        )
    },


    {
        "question": "What factors affect home loan eligibility?",

        "reference": (
            "Income, credit history, employment stability, "
            "existing financial liabilities, and applicable "
            "property-related assessment can affect eligibility."
        )
    },


    {
        "question": "Are salary slips required?",

        "reference": (
            "Salaried applicants should submit recent salary "
            "slips as part of the income verification process."
        )
    },


    {
        "question": "What affects home loan interest rates?",

        "reference": (
            "Interest rates depend on the applicant's profile "
            "and loan tenure."
        )
    },


    {
        "question": "Can self-employed applicants apply?",

        "reference": (
            "Self-employed applicants can be assessed, and "
            "additional income documents may be requested "
            "for verification."
        )
    }

]


def main():

    # Print the evaluation dataset so we can
    # verify what we have created.
    print("=" * 70)
    print("EVALUATION DATASET")
    print("=" * 70)


    # Loop through every evaluation question.
    for index, item in enumerate(
        EVALUATION_DATASET,
        start=1
    ):

        print(f"\nQuestion {index}:")
        print(item["question"])

        print("\nReference:")
        print(item["reference"])

        print("-" * 70)


# Execute main() only when this file is
# run directly.
if __name__ == "__main__":
    main()