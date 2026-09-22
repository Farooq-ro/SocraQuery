import json
import random

from llm import generate


class QuizEngine:
    """
    Handles quiz generation using the processed study material.

    Responsibilities
    ----------------
    • Build prompts
    • Generate quizzes with Gemma
    • Parse model output
    • Validate quiz structure
    • Randomize answer positions
    • Store the current quiz

    Grading, statistics and revision recommendations
    are implemented in Parts 2 and 3.
    """

    # -------------------------------------------------
    # Constructor
    # -------------------------------------------------

    def __init__(self, knowledge_engine):

        self.engine = knowledge_engine

        self.current_quiz = None
        self.current_topics = []

        self.last_result = None
        self.performance_history = []

    # -------------------------------------------------
    # Randomize Options
    # -------------------------------------------------

    def randomize_options(self, quiz):
        """
        Gemma is instructed to always place the correct
        answer first (index 0).

        This function shuffles the options and updates
        the answer index accordingly.
        """

        for question in quiz["questions"]:

            correct_option = question["options"][0]

            options = question["options"][:]

            random.shuffle(options)

            question["options"] = options
            question["answer"] = options.index(correct_option)

        return quiz

    # -------------------------------------------------
    # Prompt Builder
    # -------------------------------------------------

    def build_prompt(
        self,
        topic,
        questions=10,
        difficulty="Medium"
    ):

        content = self.engine.get_content(topic)

        MAX_CONTEXT = 3000

        if len(content) > MAX_CONTEXT:
            content = content[:MAX_CONTEXT]

        prompt = f"""
You are creating a university-level multiple choice quiz.

Generate exactly {questions} {difficulty} questions.

Topic:
{topic}

Study Material:
{content}

Rules:

• Use ONLY the supplied study material.
• Do NOT use outside knowledge.
• If information is missing, do not invent it.
• Every question must have exactly four options.
• Exactly one option must be correct.
• Place the correct option FIRST.
• Set "answer" to 0.
• Include a short explanation.
• Avoid repeating the same concept.
• Return ONLY valid JSON.

Difficulty Guidelines

Easy
- Definitions
- Direct facts

Medium
- Characteristics
- Comparisons
- Uses

Hard
- Relationships
- Applications
- Reasoning from the study material

Return this exact JSON format:

{{
    "topics": ["{topic}"],
    "difficulty": "{difficulty}",
    "questions":
    [
        {{
            "question": "",
            "options":
            [
                "",
                "",
                "",
                ""
            ],
            "answer": 0,
            "explanation": ""
        }}
    ]
}}
"""

        return prompt

    # -------------------------------------------------
    # Parse Response
    # -------------------------------------------------

    def parse_response(self, response):

        response = response.strip()

        if response.startswith("```json"):
            response = response.replace(
                "```json",
                "",
                1
            )

        if response.startswith("```"):
            response = response.replace(
                "```",
                "",
                1
            )

        if response.endswith("```"):
            response = response[:-3]

        response = response.strip()

        start = response.find("{")
        end = response.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("JSON object not found.")

        response = response[start:end + 1]

        quiz = json.loads(response)

        if "topics" not in quiz and "topic" in quiz:
            quiz["topics"] = [quiz.pop("topic")]

        return quiz

    # -------------------------------------------------
    # Validate Quiz
    # -------------------------------------------------

    def validate_quiz(self, quiz):

        if not isinstance(quiz, dict):
            return False

        required = [
            "topics",
            "difficulty",
            "questions"
        ]

        for field in required:
            if field not in quiz:
                return False

        if not isinstance(quiz["questions"], list):
            return False

        for question in quiz["questions"]:

            required_fields = [
                "question",
                "options",
                "answer",
                "explanation"
            ]

            for field in required_fields:
                if field not in question:
                    return False

            if not isinstance(question["options"], list):
                return False

            if len(question["options"]) != 4:
                return False

            if len(set(question["options"])) != 4:
                return False

            if not isinstance(question["answer"], int):
                return False

            if question["answer"] not in [0, 1, 2, 3]:
                return False

            if not isinstance(question["question"], str):
                return False

            if not isinstance(question["explanation"], str):
                return False

        return True

    # -------------------------------------------------
    # Generate Quiz
    # -------------------------------------------------

    def generate_quiz(
        self,
        topics,
        questions=10,
        difficulty="Medium"
    ):

        topic = topics[0]

        for attempt in range(2):

            prompt = self.build_prompt(
                topic,
                questions,
                difficulty
            )

            response = generate(prompt)

            try:
                quiz = self.parse_response(response)

            except Exception as e:

                if attempt == 0:
                    continue

                print(response)

                raise ValueError(
                    "The configured LLM returned invalid JSON."
                ) from e

            if not self.validate_quiz(quiz):

                if attempt == 0:
                    continue

                raise ValueError(
                    "Invalid quiz returned by the configured LLM."
                )

            quiz = self.randomize_options(quiz)

            self.current_quiz = quiz
            self.current_topics = quiz["topics"]

            return quiz

        raise ValueError(
            "Quiz generation failed."
        )
        
        # -------------------------------------------------
    # Grade Quiz
    # -------------------------------------------------

    def grade_quiz(
        self,
        user_answers
    ):
        """
        Grades the current quiz and stores the results.
        """

        if self.current_quiz is None:
            raise ValueError(
                "No quiz has been generated."
            )

        questions = self.current_quiz["questions"]

        if len(user_answers) != len(questions):
            raise ValueError(
                "Number of answers does not match the number of questions."
            )

        results = []
        score = 0

        for index, question in enumerate(questions):

            user_answer = user_answers[index]
            correct_answer = question["answer"]

            is_correct = (
                user_answer == correct_answer
            )

            if is_correct:
                score += 1

            results.append(
                {
                    "question":
                        question["question"],

                    "options":
                        question["options"],

                    "user_answer":
                        user_answer,

                    "correct_answer":
                        correct_answer,

                    "correct":
                        is_correct,

                    "explanation":
                        question["explanation"]
                }
            )

        self.last_result = {
            "score": score,
            "total": len(questions),
            "percentage": round(
                (score / len(questions)) * 100,
                2
            ),
            "results": results
        }

        return self.last_result

    # -------------------------------------------------
    # Quiz Summary
    # -------------------------------------------------

    def get_quiz_summary(self):
        """
        Returns basic information about
        the currently loaded quiz.
        """

        if self.current_quiz is None:
            return None

        return {
            "topics":
                self.current_topics,

            "difficulty":
                self.current_quiz["difficulty"],

            "questions":
                len(
                    self.current_quiz["questions"]
                )
        }

    # -------------------------------------------------
    # Current Quiz
    # -------------------------------------------------

    def get_current_quiz(self):
        """
        Returns the active quiz.
        """

        return self.current_quiz

    # -------------------------------------------------
    # Last Result
    # -------------------------------------------------

    def get_last_result(self):
        """
        Returns the last graded quiz.
        """

        return self.last_result

    # -------------------------------------------------
    # Calculate Score
    # -------------------------------------------------

    def calculate_score(self):
        """
        Returns the percentage score
        from the last quiz.
        """

        if self.last_result is None:
            return 0

        return self.last_result["percentage"]

    # -------------------------------------------------
    # Print Results
    # -------------------------------------------------

    def print_results(self):
        """
        Prints a formatted quiz report.
        Useful during backend testing.
        """

        if self.last_result is None:
            print(
                "No quiz has been graded."
            )
            return

        print("\n" + "=" * 60)
        print("Quiz Results")
        print("=" * 60)

        print(
            f"Score: "
            f"{self.last_result['score']}"
            f"/"
            f"{self.last_result['total']}"
            f" "
            f"({self.last_result['percentage']}%)"
        )

        print()

        for index, result in enumerate(
            self.last_result["results"],
            start=1
        ):

            status = (
                "✓ Correct"
                if result["correct"]
                else "✗ Incorrect"
            )

            print(
                f"Question {index}"
            )

            print(
                result["question"]
            )

            print(
                status
            )

            if result["user_answer"] != -1:

                print(
                    "Your Answer:",
                    result["options"][
                        result["user_answer"]
                    ]
                )

            else:

                print(
                    "Your Answer: Not Answered"
                )

            print(
                "Correct Answer:",
                result["options"][
                    result["correct_answer"]
                ]
            )

            print(
                "Explanation:",
                result["explanation"]
            )

            print("-" * 60)
            
        # -------------------------------------------------
    # Record Attempt
    # -------------------------------------------------

    def record_attempt(self):
        """
        Saves the most recent quiz result to the
        performance history.
        """

        if self.last_result is None:
            return

        self.performance_history.append(
            {
                "topics": self.current_topics.copy(),
                "difficulty": self.current_quiz["difficulty"],
                "score": self.last_result["score"],
                "total": self.last_result["total"],
                "percentage": self.last_result["percentage"]
            }
        )

    # -------------------------------------------------
    # Weak Topics
    # -------------------------------------------------

    def get_weak_topics(
        self,
        threshold=70
    ):
        """
        Returns topics where the average score is
        below the specified threshold.
        """

        if not self.performance_history:
            return []

        topic_scores = {}

        for attempt in self.performance_history:

            percentage = attempt["percentage"]

            for topic in attempt["topics"]:

                topic_scores.setdefault(
                    topic,
                    []
                ).append(percentage)

        weak_topics = []

        for topic, scores in topic_scores.items():

            average = sum(scores) / len(scores)

            if average < threshold:

                weak_topics.append(
                    {
                        "topic": topic,
                        "average": round(
                            average,
                            2
                        )
                    }
                )

        weak_topics.sort(
            key=lambda x: x["average"]
        )

        return weak_topics

    # -------------------------------------------------
    # Performance Summary
    # -------------------------------------------------

    def get_performance_summary(self):
        """
        Returns an overall performance summary.
        """

        if not self.performance_history:

            return {
                "attempts": 0,
                "average_score": 0,
                "best_score": 0,
                "latest_score": 0
            }

        percentages = [
            attempt["percentage"]
            for attempt in self.performance_history
        ]

        return {
            "attempts":
                len(self.performance_history),

            "average_score":
                round(
                    sum(percentages)
                    / len(percentages),
                    2
                ),

            "best_score":
                max(percentages),

            "latest_score":
                percentages[-1]
        }

    # -------------------------------------------------
    # Revision Recommendation
    # -------------------------------------------------

    def recommend_revision(
        self,
        threshold=70
    ):
        """
        Generates simple revision recommendations
        based on previous quiz performance.
        """

        weak_topics = self.get_weak_topics(
            threshold
        )

        if not weak_topics:

            return (
                "Excellent progress! "
                "No major weak topics detected."
            )

        recommendations = []

        for item in weak_topics:

            recommendations.append(
                f"• Revise {item['topic']} "
                f"(Average: {item['average']}%)"
            )

        return "\n".join(recommendations)


# -------------------------------------------------
# Backend Test
# -------------------------------------------------

if __name__ == "__main__":

    class DummyKnowledgeEngine:

        def get_content(self, topic):

            return f"""
{topic} is a sample topic.

This text exists only to test the
QuizEngine without loading the full
KnowledgeEngine.
"""

    engine = DummyKnowledgeEngine()

    quiz_engine = QuizEngine(engine)

    try:

        quiz = quiz_engine.generate_quiz(
            topics=["Sample Topic"],
            questions=5,
            difficulty="Medium"
        )

        print("Quiz generated successfully.\n")

        answers = [
            0
            for _ in quiz["questions"]
        ]

        quiz_engine.grade_quiz(
            answers
        )

        quiz_engine.print_results()

        quiz_engine.record_attempt()

        print("\nPerformance Summary")

        print(
            quiz_engine.get_performance_summary()
        )

        print("\nWeak Topics")

        print(
            quiz_engine.get_weak_topics()
        )

        print("\nRecommendations")

        print(
            quiz_engine.recommend_revision()
        )

    except Exception as e:

        print(
            "Quiz Engine Error:"
        )

        print(e)
