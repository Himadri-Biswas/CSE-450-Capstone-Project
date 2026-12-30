# CSE 450 | Capstone Project: TalentPulse

**An HR platform that helps a company hire fairly, train its people, and see who may leave before they resign.**

Capstone project for CSE 450, Department of CSE, BUET. Group 03, session 2024-2025, September 2026.

[![TalentPulse](https://himadri-biswas.github.io/assets/images/portfolio/talentpulse1.png)](https://cap-frontend-one.vercel.app)

**[Open the live app](https://cap-frontend-one.vercel.app)** · **[Application code](https://github.com/Himadri-Biswas/Cap-frontend)** · **[Model APIs](#links)**

This repository is a guide to the project and holds no code. Everything is linked below.

## Contents

- [Links](#links)
- [The problem](#the-problem)
- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Module 1: Fair resume screening](#module-1-fair-resume-screening)
- [Module 2: Skill gaps and learning paths](#module-2-skill-gaps-and-learning-paths)
- [Module 3: Attrition prediction](#module-3-attrition-prediction)
- [Trying the APIs](#trying-the-apis)
- [Tech stack](#tech-stack)
- [Limits](#limits)
- [Team](#team)
- [References](#references)

## Links

| | Link |
|---|---|
| Live app | [cap-frontend-one.vercel.app](https://cap-frontend-one.vercel.app) |
| Application code (React and Express) | [github.com/Himadri-Biswas/Cap-frontend](https://github.com/Himadri-Biswas/Cap-frontend) |

The machine learning models run as four separate services on Hugging Face Spaces:

| Service | Module | Space | API docs |
|---|---|---|---|
| Skill Extractor API | 1 | [module-1-skill-extractor](https://huggingface.co/spaces/ijsasif/module-1-skill-extractor) | [/docs](https://ijsasif-module-1-skill-extractor.hf.space/docs) |
| Ranking and Debiasing API | 1 | [module-1-ranking-debiasing](https://huggingface.co/spaces/ijsasif/module-1-ranking-debiasing) | [/docs](https://ijsasif-module-1-ranking-debiasing.hf.space/docs) |
| Learning Path API | 2 | [talent-matching-api](https://huggingface.co/spaces/rafatkabir/talent-matching-api) | [/docs](https://rafatkabir-talent-matching-api.hf.space/docs) |
| Attrition API | 3 | [talentpulse-backend](https://huggingface.co/spaces/himadribiswas/talentpulse-backend) | [/docs](https://himadribiswas-talentpulse-backend.hf.space/docs) |

The Spaces are on a free plan and go to sleep when nobody uses them. The first request after that can take up to a minute.

## The problem

Most HR software that small and mid-sized companies can afford keeps records but does not help with decisions. Three problems are left to guesswork:

- Resumes are read by hand, and a university name or a surname can sway the reader.
- Training is suggested without a plan, a cost or a timeline.
- The company learns that someone is unhappy when the resignation letter arrives.

Tools that address these exist, but they are priced for large enterprises. TalentPulse covers all three in one web app that runs on free hosting. Our industry mentors at IQVIA advised us to focus on this part of HR.

## What it does

One account can hold several roles, and each role has its own workspace.

**Applicants** build a CV library, apply for jobs and follow the status of each application.

**Employees** see their own risk reading in plain language, the learning paths recommended to them, and internal openings.

**Administrators** get the rest:

- Post jobs, with the required skills extracted from the description.
- Run a Fair-Screen report that ranks applicants and shows how much their background affected the score.
- See who is at risk of leaving, why, and what might help.
- Generate a learning path for one employee or a group.
- Use Job Match to find current employees who could fill an open role.

The models only recommend. A person makes every decision to shortlist, reject, hire or intervene.

## Architecture

```mermaid
flowchart LR
    U[React app<br/>Vercel] --> E[Express API<br/>Vercel serverless]
    C[Clerk<br/>sign-in and roles] --- E
    E --> D[(MongoDB Atlas<br/>records and CV files)]
    E --> S1[Skill Extractor]
    E --> S2[Ranking and Debiasing]
    E --> S3[Learning Path]
    E --> S4[Attrition]
    subgraph HF[Hugging Face Spaces, FastAPI]
        S1
        S2
        S3
        S4
    end
```

The Express server handles sign-in checks, business logic and the database, and it makes most of the model calls. A few screens also call a model service directly from the browser. Each model has its own container, so a slow one does not hold up the rest of the app and each can be updated separately.

## Module 1: Fair resume screening

**Matching.** We fine-tuned a Sentence-BERT encoder (`all-MiniLM-L6-v2`) on 1,125 resumes and 147 job descriptions from 49 job categories. A resume and a job description are each turned into a vector, and their cosine similarity is the match score. Training included hard negatives, such as a data analyst's resume against a data engineer's job, so the model learns fine differences.

**Debiasing.** A second version of the encoder is trained against four small networks that try to guess the candidate's gender, university tier, skin colour and ethnicity from the vector. A Gradient Reversal Layer flips their training signal, which pushes the encoder to hide that information while it keeps matching well.

**Skill extraction.** GLiNER, a zero-shot entity recognition model, pulls skills out of PDF, DOCX and text files.

Matching results on 901 test pairs:

| Method | AUC-ROC | NDCG@10 | Best F1 |
|---|---|---|---|
| TF-IDF | 0.951 | 0.978 | 0.884 |
| Sentence-BERT before fine-tuning | 0.869 | 0.936 | 0.766 |
| **Our fine-tuned model** | **0.9998** | **1.000** | **0.993** |

These scores are close to perfect partly because the test is easy. It uses mostly synthetic text, and even TF-IDF does well on it. In a harder test, with job descriptions the model had never seen, it still picked the right category first 98.5% of the time.

How well a new classifier can guess a candidate's background from the vector (lower is better):

| Attribute | Before debiasing | After debiasing | Random guess |
|---|---|---|---|
| Gender | 0.822 | 0.583 | 0.500 |
| University tier | 0.595 | 0.482 | 0.333 |
| Skin colour | 0.468 | 0.446 | 0.333 |
| Ethnicity | 0.739 | 0.739 | 0.167 |

Debiasing removes much of the signal for gender and university tier. It does not help with ethnicity, where the classifier scores 0.739 both times. That is also what it would get by always guessing the largest group. The selection rates of different groups were already close before debiasing, so the effect on who gets shortlisted is small.

## Module 2: Skill gaps and learning paths

Given a resume and a target job, this module works out what is missing and plans how to learn it.

1. **Extract skills** from both texts with GLiNER, then map them to a list of 72 standard skills. Jaro-Winkler matching handles spelling variants.
2. **Measure the gap** for each required skill. Related knowledge earns partial credit, using Sentence-BERT similarity and a graph of how skills relate.
3. **Pick courses** from a catalogue of 61 real courses. A greedy planner aims for the most value within a time and money limit.
4. **Order them** so that prerequisites come first.

| Skill extraction | Precision | Recall | F1 |
|---|---|---|---|
| Resumes | 0.898 | 0.993 | 0.943 |
| Job descriptions | 0.755 | 0.982 | 0.854 |

On clean text a simple keyword matcher does about as well. The model earns its place on messy text: with typos added, the keyword matcher drops to an F1 of about 0.71 and ours stays at 0.95.

We also generated 1,600 learning paths under different limits. None placed a course before its prerequisite. With the default limits of 200 hours and $500, paths covered 81% of the gaps on average, and 9 out of 100 went over a limit.

## Module 3: Attrition prediction

**Predict.** An XGBoost model estimates how likely an employee is to leave. It is trained on the public IBM HR Analytics dataset (1,470 employees). We added four features of our own: pay compared with the department average, time without promotion, a burnout signal and overall satisfaction.

**Explain.** SHAP shows the five factors that push each person's score up or down the most.

**Suggest.** A counterfactual engine, modelled on DiCE, looks for changes HR could actually make, such as less overtime or a raise. It never suggests changing age or gender. Each suggestion is checked by running the model again on the changed record.

| Metric | Value |
|---|---|
| AUC-ROC on the test set | 0.801 |
| AUC-ROC over ten cross-validation folds | 0.808 |
| Leavers caught (recall) | 48.9% |
| Flagged employees who did leave (precision) | 50.0% |
| Average drop in predicted risk from the suggestions | 36.1 points |

The risk tiers put people in the right order. In cross-validation, the share who really left was:

| Tier | Score | Actually left |
|---|---|---|
| Low | below 0.30 | 8.5% |
| Medium | 0.30 to 0.49 | 19.7% |
| High | 0.50 to 0.69 | 33.8% |
| Critical | 0.70 and above | 67.4% |

The score is best read as a ranking and not as an exact chance of leaving. A plain logistic regression reached a slightly higher AUC (0.825). We kept XGBoost because the explanations and suggestions are built on it.

## Trying the APIs

Each service has an interactive page at `/docs` where you can send requests from the browser. These are the main endpoints:

| Service | Endpoint | Purpose |
|---|---|---|
| Skill Extractor | `POST /extract-text` | Skills from plain text |
| | `POST /extract-skills` | Skills from an uploaded file |
| | `POST /read-file` | Text from an uploaded file |
| Ranking and Debiasing | `POST /rank-candidates` | Rank candidates against a job |
| | `POST /rank-candidates/upload` | The same, with uploaded resumes |
| Learning Path | `POST /analyze-text` | Gap analysis and learning path from text |
| | `POST /analyze` | The same, from an uploaded file |
| | `GET /skills`, `GET /courses` | Browse the skill list and course catalogue |
| Attrition | `POST /infer` | Risk, explanation and suggestions for one employee |
| | `GET /infer/{employee_number}` | The same, for a stored sample employee |
| | `GET /employees` | List the sample employees |

Two quick examples:

```bash
# Attrition risk, reasons and suggestions for sample employee 1
curl https://himadribiswas-talentpulse-backend.hf.space/infer/1

# Skills found in a sentence
curl -X POST https://ijsasif-module-1-skill-extractor.hf.space/extract-text \
  -H "Content-Type: application/json" \
  -d '{"text": "Backend developer with Python, FastAPI, Docker and PostgreSQL experience."}'
```

These are public demo services, so please do not send real personal data to them.

To run the web app on your own machine, see the [application repository](https://github.com/Himadri-Biswas/Cap-frontend).

## Tech stack

| Part | Tools |
|---|---|
| Frontend | React 19, Vite, Tailwind CSS, Framer Motion |
| Backend | Node.js, Express 5, Mongoose |
| Database and files | MongoDB Atlas, GridFS |
| Sign-in and roles | Clerk |
| Machine learning | PyTorch, Sentence-Transformers, GLiNER, XGBoost, scikit-learn, SHAP, NetworkX |
| Model services | Python, FastAPI, Docker |
| Hosting | Vercel, Hugging Face Spaces |

## Limits

- **The data is not from a real company.** Most resumes and all job descriptions are synthetic, the bias in the fairness data was added by us, and the IBM dataset is fictional. Results on real applicants may differ.
- **Ethnicity bias is not solved.** The smallest groups have only 90 to 114 resumes each in our data.
- **Skin colour is simulated.** No real CV states it. The field exists only to test the method.
- **Module 2 tends to be strict about the job and generous about the person.** It often reads "preferred" skills as required, and it overestimates how well someone knows a skill.
- **The suggestions are not proven to work on people.** They lower the model's prediction. Showing that they keep someone in the job would need a real trial.
- **No HR professional outside the project has tested it unaided.** It is a student project and is not ready to make decisions about real people.

## Team

Group 03:

- Anuron Maitro
- Md. Asif Ali
- Md. Maruf Hasan Rubab
- Himadri Gobinda Biswas
- Md. Rafat Kabir

Supervised by **Dr. Sadia Sharmin**, Associate Professor, Department of CSE, BUET, with guidance from industry mentors at **IQVIA**.

## References

1. N. Reimers, I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.
2. Y. Ganin, V. Lempitsky. *Unsupervised Domain Adaptation by Backpropagation.* ICML 2015.
3. T. Chen, C. Guestrin. *XGBoost: A Scalable Tree Boosting System.* KDD 2016.
4. S. Lundberg, S.-I. Lee. *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017.
5. R. K. Mothilal, A. Sharma, C. Tan. *Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations.* FAT* 2020.
6. U. Zaratiana et al. *GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer.* NAACL 2024.

Datasets: [IBM HR Analytics Employee Attrition](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) and [Updated Resume Dataset](https://www.kaggle.com/datasets/jillanisofttech/updated-resume-dataset), both on Kaggle. We added more resume categories, the job descriptions and the fairness dataset ourselves.
