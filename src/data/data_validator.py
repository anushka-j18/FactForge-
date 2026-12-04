
import re


class ResearchDataValidator:
    """
    Validates ResearchAgentOutput received from Member 1.

    Checks:
    - Required fields
    - Data types
    - Duplicate IDs
    - Claim-to-source relationships
    - Claim-to-sub-question relationships
    - Exact quotation grounding
    """

    TOP_LEVEL_FIELDS = {
        "original_query",
        "sources",
        "extracted_claims",
        "sub_questions"
    }

    SOURCE_FIELDS = {
        "source_id",
        "url",
        "domain",
        "title",
        "raw_text"
    }

    CLAIM_FIELDS = {
        "claim_id",
        "sub_question_id",
        "source_id",
        "claim_text",
        "exact_quote"
    }

    SUBQUESTION_FIELDS = {
        "sub_question_id",
        "question_text"
    }

    def normalize_text(self, text):
        """Normalize whitespace and case for quotation comparison."""
        return re.sub(r"\s+", " ", text).strip().casefold()

    def validate(self, data):

        errors = []
        warnings = []

        # 1. Validate top-level structure
        if not isinstance(data, dict):
            return {
                "is_valid": False,
                "errors": ["Research data must be a dictionary."],
                "warnings": [],
                "summary": {}
            }

        missing_fields = self.TOP_LEVEL_FIELDS - set(data.keys())

        for field in missing_fields:
            errors.append(f"Missing top-level field: {field}")

        if missing_fields:
            return {
                "is_valid": False,
                "errors": errors,
                "warnings": warnings,
                "summary": {}
            }

        # 2. Validate collection types
        for field in ["sources", "extracted_claims", "sub_questions"]:
            if not isinstance(data[field], list):
                errors.append(f"{field} must be a list.")

        if errors:
            return {
                "is_valid": False,
                "errors": errors,
                "warnings": warnings,
                "summary": {}
            }

        sources = data["sources"]
        claims = data["extracted_claims"]
        questions = data["sub_questions"]

        # 3. Build lookup maps and check duplicate IDs
        source_map = {}
        question_map = {}

        for index, source in enumerate(sources):

            if not isinstance(source, dict):
                errors.append(f"Source at index {index} must be a dictionary.")
                continue

            missing = self.SOURCE_FIELDS - set(source.keys())

            for field in missing:
                errors.append(
                    f"Source at index {index} missing field: {field}"
                )

            source_id = source.get("source_id")

            if isinstance(source_id, str) and source_id.strip():

                if source_id in source_map:
                    errors.append(f"Duplicate source_id: {source_id}")
                else:
                    source_map[source_id] = source

            for field in ["url", "domain", "title", "raw_text"]:
                if field in source and not isinstance(source[field], str):
                    errors.append(
                        f"Source {source_id}: {field} must be a string."
                    )

        for index, question in enumerate(questions):

            if not isinstance(question, dict):
                errors.append(
                    f"Sub-question at index {index} must be a dictionary."
                )
                continue

            missing = self.SUBQUESTION_FIELDS - set(question.keys())

            for field in missing:
                errors.append(
                    f"Sub-question at index {index} missing field: {field}"
                )

            question_id = question.get("sub_question_id")

            if isinstance(question_id, str) and question_id.strip():

                if question_id in question_map:
                    errors.append(
                        f"Duplicate sub_question_id: {question_id}"
                    )
                else:
                    question_map[question_id] = question

        # 4. Validate individual claims
        seen_claim_ids = set()

        for index, claim in enumerate(claims):

            if not isinstance(claim, dict):
                errors.append(
                    f"Claim at index {index} must be a dictionary."
                )
                continue

            missing = self.CLAIM_FIELDS - set(claim.keys())

            for field in missing:
                errors.append(
                    f"Claim at index {index} missing field: {field}"
                )

            claim_id = claim.get("claim_id")
            source_id = claim.get("source_id")
            question_id = claim.get("sub_question_id")

            # Validate duplicate claim IDs
            if isinstance(claim_id, str) and claim_id.strip():

                if claim_id in seen_claim_ids:
                    errors.append(f"Duplicate claim_id: {claim_id}")
                else:
                    seen_claim_ids.add(claim_id)

            # Validate claim text and quote types
            for field in ["claim_text", "exact_quote"]:
                value = claim.get(field)

                if not isinstance(value, str):
                    errors.append(
                        f"Claim {claim_id}: {field} must be a string."
                    )
                elif not value.strip():
                    errors.append(
                        f"Claim {claim_id}: {field} cannot be empty."
                    )

            # Validate source reference
            if source_id not in source_map:
                errors.append(
                    f"Claim {claim_id} references unknown source_id: {source_id}"
                )

            # Validate sub-question reference
            if question_id not in question_map:
                errors.append(
                    f"Claim {claim_id} references unknown "
                    f"sub_question_id: {question_id}"
                )

            # Validate exact quotation against linked source
            source = source_map.get(source_id)

            if source and isinstance(claim.get("exact_quote"), str):

                quote = self.normalize_text(claim["exact_quote"])
                raw_text = source.get("raw_text", "")

                if isinstance(raw_text, str):
                    source_text = self.normalize_text(raw_text)

                    if quote and quote not in source_text:
                        errors.append(
                            f"Claim {claim_id}: exact_quote not found "
                            f"in source {source_id}."
                        )

        # 5. Warnings
        if not claims:
            warnings.append("Research output contains no extracted claims.")

        if not sources:
            warnings.append("Research output contains no sources.")

        if not questions:
            warnings.append("Research output contains no sub-questions.")

        if data.get("attempt_number", 1) < 1:
            errors.append("attempt_number must be at least 1.")

        return {
            "is_valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "summary": {
                "total_sources": len(sources),
                "total_claims": len(claims),
                "total_sub_questions": len(questions),
                "total_errors": len(errors),
                "total_warnings": len(warnings)
            }
        }
