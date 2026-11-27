# Data-Quality Report

- **Raw dataset shape:** `375 rows x 6 columns`
- **Empty rows removed:** `2`
- **Low-salary anomaly treatment:** Corrected 350 -> 35000 (suspected data-entry error matching peer profile)
- **Exact duplicates removed:** `49`
- **Final cleaned dataset shape:** `324 rows x 7 columns`
- **Unique raw job titles:** `174` | **Unique standardized job titles:** `170`

## Issue Summary Table

| Issue | Affected_Records | Example_Records | Treatment_Applied | Justification |
| --- | --- | --- | --- | --- |
| Completely blank rows (all columns NaN) | 2 | CSV indices [172, 260] (all fields empty) | Dropped rows with all values missing | Rows contain zero observed values; imputing all 6 columns would fabricate synthetic records. |
| Extreme low salary anomaly ($350) | 1 | Index 259: 29, Male, Bachelor's, Junior Business Operations Analyst, 1.5 yrs, Salary=350 | Corrected 350 -> 35000 (suspected data-entry error matching peer profile) | Index 218 has identical attributes with Salary=35000; next lowest valid salary is $30,000, indicating a suspected missing-two-zeros data-entry error. |
| Exact duplicate non-null records | 49 | 35, Female, Bachelor's, Senior Marketing Analyst, 8.0 yrs, $85,000 (appears 6 times) | Removed 49 exact duplicate rows (kept first occurrence) | Prevents train-test data leakage in ML evaluation and avoids inflating statistical significance; sensitivity check retained in EDA/ANOVA. |
| Integer columns stored as float64 due to NaNs | 373 | Age (32.0 -> 32), Salary (90000.0 -> 90000) | Converted Age and Salary to int64; kept Years of Experience as float64 | Age and Salary are whole numbers; Years of Experience includes valid half-year increments (0.5, 1.5). |
| Abbreviated job title variants | 18 | Customer Service Rep -> Customer Service Representative; Director of HR -> Director of Human Resources | Preserved original Job Title and added Job_Title_Standardized column | Unifies equivalent abbreviations without losing seniority distinctions (Junior, Senior, Manager, Director, VP, Chief). |
