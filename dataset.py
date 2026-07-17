"""
Generates a synthetic but realistic labeled dataset of phishing and
legitimate ("safe") emails for training/testing the classifier.

Each record has: subject, body, sender, label ('phishing' or 'safe')
The templates are built from randomized components so re-running
produces varied (but reproducible, via a fixed seed) data.
"""

import random

random.seed(42)

# ---------------------------------------------------------------------
# Building blocks for PHISHING emails
# ---------------------------------------------------------------------
PHISH_BRANDS = [
    "PayPal", "Apple", "Microsoft 365", "Bank of America", "Netflix",
    "Amazon", "Chase Bank", "DHL", "IRS", "LinkedIn", "Wells Fargo",
    "Google", "Facebook", "Instagram", "Dropbox"
]

PHISH_SUBJECTS = [
    "Urgent: Your {brand} account has been suspended",
    "Action Required: Verify your {brand} account now",
    "Your {brand} password will expire in 24 hours",
    "Security Alert: Unusual sign-in activity on your {brand} account",
    "{brand}: Confirm your identity to avoid account closure",
    "You have won a {brand} gift card! Claim now",
    "Invoice attached - payment overdue - {brand}",
    "Your {brand} package could not be delivered",
    "Final Notice: {brand} account will be permanently deleted",
    "Re: Refund pending - verify your {brand} billing details",
]

PHISH_URLS = [
    "http://192.168.44.21/secure/login",
    "http://bit.ly/3xJ9kLp",
    "http://{brand_lower}-verify-account.com/login",
    "http://secure-{brand_lower}.account-update.info",
    "http://{brand_lower}.com.security-check.ru/verify",
    "https://tinyurl.com/2p8xk4nd",
    "http://{brand_lower}support.verify-user-data.com",
    "http://free-gift-{brand_lower}.click/claim",
]

PHISH_BODY_TEMPLATES = [
    "Dear valued customer,\n\nWe detected unusual activity on your {brand} "
    "account. Your account has been temporarily limited. To restore full "
    "access, please verify your identity immediately by clicking the link "
    "below:\n\n{url}\n\nFailure to verify within 24 hours will result in "
    "permanent suspension of your account. This is your final warning.\n\n"
    "{brand} Security Team",

    "ATTENTION!!!\n\nYour {brand} account password has expired. Click here "
    "to reset your password now and avoid losing access:\n\n{url}\n\n"
    "Act now, this offer/link expires soon! Do not ignore this message, "
    "your account security depends on it.",

    "Congratulations! You have been selected to receive a special "
    "{brand} reward. To claim your prize, verify your account details "
    "at the link below within 48 hours:\n\n{url}\n\nEnter your username, "
    "password and credit card information to confirm eligibility.",

    "This is an automated notice from {brand} billing department. Your "
    "recent invoice of $499.99 could not be processed. Please update your "
    "payment information immediately to avoid service interruption:\n\n"
    "{url}\n\nKindly confirm your login credentials to proceed.",

    "Dear Customer,\n\nYour parcel could not be delivered due to an "
    "incomplete address. Please confirm your details and pay a small "
    "redelivery fee here:\n\n{url}\n\nFailure to respond within 24 hrs "
    "will result in the parcel being returned to sender.",

    "We noticed a login attempt from an unrecognized device located in "
    "Moscow, Russia. If this wasn't you, secure your {brand} account "
    "immediately by verifying your credentials:\n\n{url}\n\nYour account "
    "will be locked in 12 hours if no action is taken.",
]

# ---------------------------------------------------------------------
# Building blocks for SAFE / legitimate emails
# ---------------------------------------------------------------------
SAFE_SENDERS = [
    "hr@company.com", "newsletter@techcrunch.com", "no-reply@github.com",
    "team@slack.com", "billing@spotify.com", "support@zoom.us",
    "notifications@atlassian.com", "friend.name@gmail.com",
    "professor.smith@university.edu", "events@meetup.com"
]

SAFE_SUBJECTS = [
    "Team meeting rescheduled to 3 PM",
    "Your weekly newsletter digest",
    "Pull request #482 merged into main",
    "Reminder: Project deadline next Friday",
    "Lunch tomorrow?",
    "Your Spotify Premium receipt",
    "Notes from today's stand-up",
    "Welcome to the team!",
    "Your Zoom meeting summary",
    "Course registration confirmation",
    "Happy Birthday!",
    "Quarterly performance review schedule",
]

SAFE_BODY_TEMPLATES = [
    "Hi team,\n\nJust a reminder that our meeting has been moved to 3 PM "
    "today in conference room B. Please bring your quarterly reports.\n\n"
    "Thanks,\nAlex",

    "Hello,\n\nHere is this week's newsletter with the latest articles on "
    "software engineering, product design, and industry trends. Click "
    "'unsubscribe' at the bottom if you no longer wish to receive these.\n\n"
    "Best,\nThe Editorial Team",

    "Hi,\n\nYour pull request #482 was successfully merged into main. "
    "The CI pipeline passed all tests. Great work!\n\nGitHub Notifications",

    "Hey,\n\nAre you free for lunch tomorrow around noon? I was thinking "
    "we could try the new place downtown.\n\nTalk soon,\nJamie",

    "Hi there,\n\nThanks for your Spotify Premium subscription. Your "
    "monthly payment of $9.99 was processed successfully. You can view "
    "your invoice in your account settings.\n\nThe Spotify Team",

    "Hello everyone,\n\nAttached are the notes from today's stand-up "
    "meeting. Please review the action items assigned to you and update "
    "the tracker by end of day.\n\nCheers,\nProject Lead",

    "Dear Student,\n\nThis email confirms your registration for "
    "CS 401: Machine Learning for the Fall semester. Classes begin "
    "September 3rd. Please check the syllabus on the course portal.\n\n"
    "Office of the Registrar",

    "Hi,\n\nYour Zoom meeting 'Q3 Planning' has ended. Recording and "
    "summary are available in your account dashboard for the next 30 days."
    "\n\nZoom Team",
]

SAFE_URLS = [
    "https://github.com/company/repo/pull/482",
    "https://open.spotify.com/account",
    "https://zoom.us/recording/12345",
    "https://university.edu/portal/courses",
    "https://company.slack.com/archives/general",
    "",  # some legitimate emails have no links at all
]


def _brand_lower(brand):
    return brand.lower().replace(" ", "").replace(".", "")


def generate_phishing_email():
    brand = random.choice(PHISH_BRANDS)
    subject = random.choice(PHISH_SUBJECTS).format(brand=brand)
    url_template = random.choice(PHISH_URLS)
    url = url_template.format(brand_lower=_brand_lower(brand))
    body_template = random.choice(PHISH_BODY_TEMPLATES)
    body = body_template.format(brand=brand, url=url)
    # occasionally add a second suspicious url
    if random.random() < 0.3:
        second = random.choice(PHISH_URLS).format(brand_lower=_brand_lower(brand))
        body += f"\n\nAlternate link: {second}"
    sender_domain = f"{_brand_lower(brand)}-security.{random.choice(['ru','tk','xyz','info','com'])}"
    sender = f"support@{sender_domain}"
    return subject, body, sender, "phishing"


def generate_safe_email():
    idx = random.randrange(len(SAFE_SUBJECTS))
    subject = SAFE_SUBJECTS[idx % len(SAFE_SUBJECTS)]
    body = random.choice(SAFE_BODY_TEMPLATES)
    url = random.choice(SAFE_URLS)
    if url:
        body += f"\n\nLink: {url}"
    sender = random.choice(SAFE_SENDERS)
    return subject, body, sender, "safe"


def build_dataset(n_per_class=300):
    rows = []
    for _ in range(n_per_class):
        rows.append(generate_phishing_email())
    for _ in range(n_per_class):
        rows.append(generate_safe_email())
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    import csv
    rows = build_dataset(300)
    with open("emails_dataset.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject", "body", "sender", "label"])
        writer.writerows(rows)
    print(f"Generated {len(rows)} emails -> emails_dataset.csv")
