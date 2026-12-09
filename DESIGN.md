**User Story:**

As a graduate student who always tries to keep track of where my money is going, because living in the big city is costly, I want an agent that can help me analyze my spending behavior wisely. To prevent overspending in my daily life by checking transactions in banking applications one by one is tough since I hold several cards, so the data is spread across many statements. It would be better if I had an agent that can understand all statements from different formats and help me summarize the budget, not only the total amount of expenditure in each category, but also query data based on my request and report to me in an easy way with visualization. Moreover, it can simulate a what-if situation so that I can plan ahead of time to manage my budget.

**Design:**

Overall, there are 2 core processes, which are WRITE and READ.

**WRITE part:** the details of the process are as follows

Ingest statement CSV file\
Find header: rule-based by finding the number of columns that appear most often in the table and summarize profile for Gemini\
&emsp;column names\
&emsp;5 unique values\
&emsp;% completeness, % numerical data, sign\
&emsp;date format\
Gemini mapping: map the profile into a structured output (json schema)\
&emsp;(Pydantic helps check format, validate_mapping checks that the column names exist)\
User confirms: Check by human (Human in the loop) the user will see money in/out\
Gemini Labels: categorize from description key into one of 16 categories\
&emsp;hard case such as transfer is not spending (e.g., paying a credit)\
Rebuild table: build table into DuckDB from the confirmed mapping after human review

**READ part:** the details of the process are as follows

Question (Natural Language from user)\
Agents,Gemini 3.5 Flash-Lite, loop up to 10 turns\
&emsp;Prompt by using dynamic instructions: static rules first, user's columns / accounts / categories last and few-shot SQL examples\
&emsp;has chat history and session\
4 Tools:\
&emsp;run_sql (Text2SQL): runs a SQL command on DuckDB\
&emsp;make_chart (Vega-Lite): creates a chart from query results\
&emsp;find_subscriptions: rule-based to find the subscription that user pays periodically\
&emsp;run_python :runs code in a sandbox for what-if situation\
Number Checker\
&emsp;limitation: checks where a number came from, so every dollar amount in answer must appear in a tool result

**Security:** the details of the process are as follows

input guardrail : the agent will not accept investment query (zero tokens)\
&emsp;regex: if [tripwire_triggered=True] agent will not run command\
&emsp;prompt: second guardrail in prompt using model intelligence\
&emsp;canned reply : answer user if the model cannot reply\
tool input guardrail:\
&emsp;allow SELECT or WITH\
&emsp;No dangerous SQL command such as INSERT / UPDATE / DELETE / DROP / ATTACH / COPY / PRAGMA / SET\
permissions on data access:\
&emsp;separate database per user\
&emsp;read-only connection\
&emsp;external access disabled\
sandbox:\
&emsp;AST check: allow only pandas, numpy, math, json, datetime, statistics library\
&emsp;separate process with application\
&emsp;CPU and memory limits\
&emsp;no file access : receipt only data after query in JSON\
&emsp;no network

![Design](design.png)

**Evaluation:**

the details of the process are as follows

For the evaluation, we have 3 main evaluation sets, which are Dev, Held-out and Final sets  from rule-based stochastic simulation.

Dev set: 15 questions for developing purpose\
Held-out set: 15 questions for hill-climb propose\
&emsp;answer correctly\
&emsp;check categorization\
Final set: 17 questions (seed 8) unseen & harder user query For example no-data question, date range question, what-if question, follow-up question and summarized\
&emsp;answer correctly\
Allow/Block user messages:\
&emsp;check guardrail\
Unseen user messages:\
&emsp;check guardrail + model (prompt)\
Unseen formats:\
&emsp;check format conversion

Checking method and  judge the behavior of the agent criteria by this matric

number_within_1pct: the answer needs to different by only 1% decimal.\
number_within_5pct: the answer needs to different by only 5% decimal.\
contains_text: have some words or phrase in answer test\
contains_all_and_not: have all words in the answer\
must-not-mention: not mention some word\
rubric (guardrail): have some phrase to answer unpass query\
count_exact (final): have the same exact number\
no_data (final): answer that is no information\
number_and_direction (final) : correct in answering and the right growing sign

For example

    {"input": "How much did I spend on coffee in October 2026?",
     "target": 112.84, "check": "number_within_1pct"}

Performance: held-out ได้ 100% แต่ final test which is hearder pass@1 82% และ pass^3 76%

**Token cost:**

an estimation of the agent costs to run per-task

Task | Call | Cost
-|-|-
Easy query (total amount, subscription related question) | 2 | $0.0010-0.0017
What-if (sandbox) | 2-6 | $0.0029
Compare/ Follow-up 2 turn | 4-8 | $0.004-0.0046
Investment related question | 0 | $0

**Metrics:**

If I scaled this up to many users, I would track

Mapping quality, measured by the correction rate  at human in the loop process\
&emsp;to improve format mapping in the future\
Correctness can be measured by % unverified answers and % of recompute queries\
&emsp;to evaluate performance of the agent\
Tokens and cost for each question, cost per customer to estimate the running computation\
&emsp;to plan the future resources for Cloud Run\
Usage can be measured by retention rate\
&emsp;to check user satisfaction

**Risks:**

I was not sure about the hallucination of the agent. In the development process I found out that some numbers that were shown in the answer sometimes were numbers that the model generated itself which is incorrect Therefore, I added one process called “Number checker” to check that all numbers in the answer message should appear in the tool result.

Another risk is the text description in the transaction may be vague or similar. For example Uber should be categorized as “Transportation”, but Uber Eats should be in “Food Delivery” . In the SQL process if we query just (WHERE merchant ILIKE '%uber%') we will get the wrong answer. I might improve my process by creating a tool that queries all unique transaction descriptions that are related to user questions before the SQL generation process.
