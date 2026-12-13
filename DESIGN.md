## User Story

As a graduate student who always tries to keep track of where my money is going, because living in the big city is costly, I want an agent that can help me analyze my spending behavior wisely. To prevent overspending in my daily life by checking transactions in banking applications one by one is tough since I hold several cards, so the data is spread across many statements. It would be better if I had an agent that can understand all statements from different formats and help me summarize the budget, not only the total amount of expenditure in each category, but also query data based on my request and report to me in an easy way with visualization. Moreover, it can simulate a what-if situation so that I can plan ahead of time to manage my budget.

## Design

Overall, there are 2 core processes, which are WRITE and READ.

**WRITE part:** the details are as follows

•&nbsp;Ingest statement CSV file\
•&nbsp;Find header: rule-based by finding the number of columns that appear most often in the table and summarize profile for Gemini\
&emsp;&emsp;◦&nbsp;The profile contains column names, 5 unique values, % completeness, % numerical data, sign and date format\
•&nbsp;Gemini mapping: map the profile into a structured output (json schema)\
&emsp;&emsp;◦&nbsp;Pydantic helps check format that the column names exist\
•&nbsp;User confirms: Check by human (Human in the loop) the user will see money in or out\
•&nbsp;Gemini Labels: categorize from description key into one of 16 categories\
&emsp;&emsp;◦&nbsp;hard case such as transfer is not spending (e.g., paying a credit from different account)\
•&nbsp;Rebuild table: build table into DuckDB from the confirmed mapping after pass the human reviewing process

**READ part:** the details are as follows

•&nbsp;Question (Plain text query from user)\
•&nbsp;Agents, I use Gemini 3.5 Flash-Lite and let it loop up to 10 turns\
&emsp;&emsp;◦&nbsp;prompt by using dynamic instructions: static rules first, user's columns / accounts / categories last and few-shot SQL examples\
&emsp;&emsp;◦&nbsp;has chat history and session\
•&nbsp;4 Tools:\
&emsp;&emsp;◦&nbsp;run_sql (Text2SQL): runs a SQL command on DuckDB\
&emsp;&emsp;◦&nbsp;make_chart (Vega-Lite): creates a chart from query results\
&emsp;&emsp;◦&nbsp;find_subscriptions: creates rule-based to find the subscription that user pays periodically\
&emsp;&emsp;◦&nbsp;run_python :runs code in a sandbox for what-if situation\
•&nbsp;Number Checker\
&emsp;&emsp;◦&nbsp;checks where a number came from, so every dollar amount in answer must appear in a tool result

**Security:** the details are as follows

•&nbsp;guardrail for input : After an agent gets an investment question whether it is explicit or implicit, it will not run the command.\
&emsp;&emsp;◦&nbsp;regex:if the text contains some word for example {“invest”,”stock”, “crypto”, “bitcoin”,“S&P 500”}\
&emsp;&emsp;◦&nbsp;second guardrail in prompt using model intelligence\
•&nbsp;guardrail for tool:\
&emsp;&emsp;◦&nbsp;allows only select or with SQL commands and does not run on dangerous SQL commands such as insert, update, delete, drop, and etc.\
•&nbsp;data access:\
&emsp;&emsp;◦&nbsp;separate database per user and read-only condition\
•&nbsp;sandbox running:\
&emsp;&emsp;◦&nbsp;AST check: allow only library like pandas, json, numpy, statistics, datetime\
&emsp;&emsp;◦&nbsp;no file access : receipt only data after query in JSON\
&emsp;&emsp;◦&nbsp;does not connect with any network or internet

![Design](design.png)

## Evaluation

the details are as follows

For the evaluation, we have 3 main evaluation sets, which are Dev, Held-out and Final sets  from rule based stochastic simulation.

•&nbsp;Dev set: 15 questions for developing purpose\
•&nbsp;Held-out set: 15 questions for hill-climb propose\
&emsp;&emsp;◦&nbsp;answer correctly\
&emsp;&emsp;◦&nbsp;check categorization\
•&nbsp;Final set: 17 questions (seed 8) unseen & harder user query For example no-data question, date range question, what-if question, follow-up question and summarized\
&emsp;&emsp;◦&nbsp;answer correctly\
•&nbsp;Allow/Block user messages:\
&emsp;&emsp;◦&nbsp;check guardrail\
•&nbsp;Unseen user messages:\
&emsp;&emsp;◦&nbsp;check guardrail + model (prompt)\
•&nbsp;Unseen formats:\
&emsp;&emsp;◦&nbsp;check format conversion

Checking method and  judge the behavior of the agent criteria by this matric

•&nbsp;number_within_1pct: the answer needs to different by only 1% decimal.\
•&nbsp;number_within_5pct: the answer needs to different by only 5% decimal.\
•&nbsp;contains_text: have some words or phrase in answer test\
•&nbsp;contains_all_and_not: have all words in the answer\
•&nbsp;must-not-mention: not mention some word\
•&nbsp;rubric (guardrail): have some phrase to answer unpass query\
•&nbsp;count_exact (final): have the same exact number\
•&nbsp;no_data (final): answer that is no information\
•&nbsp;number_and_direction (final) : correct in answering and the right growing sign

For example

    {"input": "How much did I spend on coffee in October 2026?",
     "target": 112.84, "check": "number_within_1pct"}

Performance: held-out ได้ 100% แต่ final test which is hearder pass@1 82% และ pass^3 76%

## Token cost

an estimation of the agent costs to run per-task

Task | Call | Cost
-|-|-
Easy query (total amount, subscription related question) | 2 | $0.0010-0.0017
What-if (sandbox) | 2-6 | $0.0029
Compare/ Follow-up 2 turn | 4-8 | $0.004-0.0046
Investment related question | 0 | $0

## Metrics

If I scaled this up to many users, I would track

•&nbsp;Mapping quality, measured by the correction rate  at human in the loop process\
&emsp;&emsp;◦&nbsp;to improve format mapping in the future\
•&nbsp;Correctness can be measured by % unverified answers and % of recompute queries\
&emsp;&emsp;◦&nbsp;to evaluate performance of the agent\
•&nbsp;Tokens and cost for each question, cost per customer to estimate the running computation\
&emsp;&emsp;◦&nbsp;to plan the future resources for Cloud Run\
•&nbsp;Usage can be measured by retention rate\
&emsp;&emsp;◦&nbsp;to check user satisfaction

## Risks

I was not sure about the hallucination of the agent. In the development process I found out that some numbers that were shown in the answer sometimes were numbers that the model generated itself which is incorrect Therefore, I added one process called “Number checker” to check that all numbers in the answer message should appear in the tool result.

Another risk is the text description in the transaction may be vague or similar. For example Uber should be categorized as “Transportation”, but Uber Eats should be in “Food Delivery” . In the SQL process if we query just (WHERE merchant ILIKE '%uber%') we will get the wrong answer. I might improve my process by creating a tool that queries all unique transaction descriptions that are related to user questions before the SQL generation process.
