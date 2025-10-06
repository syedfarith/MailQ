import streamlit as st
import imaplib, email, os, json
import pandas as pd
from datetime import datetime, timedelta
from groq import Groq
from Kryon import Agent, tool
import ast

# -------------------- Initialize LLM --------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

# -------------------- Email Fetch Function --------------------
def fetch_emails(email_user, email_pass, start_date, end_date):
    mail = imaplib.IMAP4_SSL("imap.gmail.com")
    mail.login(email_user, email_pass)
    mail.select("inbox")

    date_filter = f'(SINCE "{start_date}" BEFORE "{end_date}")'
    result, data = mail.search(None, date_filter)

    email_ids = data[0].split()
    emails = []

    for e_id in email_ids:
        res, msg = mail.fetch(e_id, "(RFC822)")
        raw_email = msg[0][1]
        msg_obj = email.message_from_bytes(raw_email)
        subject = msg_obj["Subject"]
        sender = msg_obj["From"]

        # Extract body
        body = ""
        if msg_obj.is_multipart():
            for part in msg_obj.walk():
                if part.get_content_type() == "text/plain":
                    body += part.get_payload(decode=True).decode(errors="ignore")
        else:
            body = msg_obj.get_payload(decode=True).decode(errors="ignore")

        emails.append({"from": sender, "subject": subject, "body": body})

    # Save to JSON
    with open("email_data.json", "w") as f:
        json.dump(emails, f, indent=4)

    mail.logout()
    return pd.DataFrame(emails)

# -------------------- Define Tools ----------------------

@tool
def email_filter_tool(query: str, emails: pd.DataFrame, llm=client):
    subject_data = "\n".join([
        f"{i}. From: {row['from']} | Subject: {row['subject']}"
        for i, row in emails.iterrows()
    ])

    prompt = f"""
    You are an intelligent email filter.
    User query: "{query}"

    Here are sender and subject pairs:
    {subject_data}

    Return only the indices (numbers) of relevant emails as a Python list.
    Example output: [0, 3, 5]
    """

    response = llm.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "system", "content": prompt}]
    )

    try:
        indices = ast.literal_eval(response.choices[0].message.content)
    except Exception:
        indices = []
    return indices


@tool
def email_summary_tool(query: str, emails: pd.DataFrame, indices: list, llm=client):
    selected_emails = [emails.iloc[i] for i in indices]
    context = "\n\n".join([
        f"From: {row['from']}\nSubject: {row['subject']}\nBody: {row['body'][:400]}"
        for row in selected_emails
    ])

    prompt = f"""
    You are a helpful email assistant.
    For each relevant email, summarize its body in 2–3 sentences, then answer the user's query naturally.
    Avoid tables, bullet points, or markdown — just plain text.

    Relevant emails:
    {context}

    User query: "{query}"
    """

    response = llm.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "system", "content": prompt}]
    )

    return response.choices[0].message.content


# -------------------- Define Agent ----------------------
class EmailAgent(Agent):
    def run(self, query: str, emails: pd.DataFrame):
        indices = email_filter_tool(query=query, emails=emails)
        result = email_summary_tool(query=query, emails=emails, indices=indices)
        return result


# -------------------- Streamlit App ----------------------
st.set_page_config(page_title="MailQ", layout="wide")

st.sidebar.title("📬 Email Configuration")
email_user = st.sidebar.text_input("Email Address")
email_pass = st.sidebar.text_input("App Password", type="password")
start_date = st.sidebar.date_input("Start Date", datetime.now() - timedelta(days=1))
end_date = st.sidebar.date_input("End Date", datetime.now())
fetch_btn = st.sidebar.button("Fetch Emails")

st.title("💬 MailQ")
st.markdown("A chatbot for your emails.")

if fetch_btn:
    with st.spinner("Fetching emails..."):
        emails_df = fetch_emails(
            email_user,
            email_pass,
            start_date.strftime("%d-%b-%Y"),
            end_date.strftime("%d-%b-%Y")
        )
        st.success(f"Fetched {len(emails_df)} emails and saved to email_data.json ✅")

# Chat Section
if os.path.exists("email_data.json"):
    emails = pd.read_json("email_data.json")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    query = st.chat_input("Ask something about your emails...")

    if query:
        agent = EmailAgent(name="email_pipeline_agent", llm=client)
        with st.spinner("Thinking..."):
            response = agent.run(query, emails)
        st.session_state.chat_history.append((query, response))

    # Display chat history like ChatGPT
    for q, r in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(r)
else:
    st.info("⬅️ Configure your email and click 'Fetch Emails' to begin.")
