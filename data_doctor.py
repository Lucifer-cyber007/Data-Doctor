"""
Data Doctor
Assignment Date: 26-02-2026
Description: Clean a dataset by handling missing values, removing duplicates,
standardizing text, and explain why cleaning matters.
"""

import pandas as pd
import numpy as np


def create_dirty_dataset():
    """Create a sample dirty dataset with various data quality issues."""
    data = {
        "Name": ["Alice", "BOB", "charlie", "  David  ", "Eve", "alice", "Frank",
                 "Grace", "bob", "Henry", "  Eve", "Isabel", "frank ", "Jack",
                 "Kate", "Alice", "Leo", "Mona", None, "Nick"],
        "Age": [25, 30, None, 22, 28, 25, 35, None, 30, 45,
                28, 31, 35, None, 27, 25, 29, 33, 40, 26],
        "Email": ["alice@email.com", "BOB@Email.COM", "charlie@email.com",
                  "david@email.com", "eve@email.com", "alice@email.com",
                  "frank@Email.com", "grace@email.com", "bob@email.com",
                  "henry@email.com", "eve@email.com", "isabel@EMAIL.com",
                  "frank@email.com", "jack@email.com", "kate@email.com",
                  "alice@email.com", "leo@email.com", "mona@email.com",
                  None, "nick@email.com"],
        "City": ["New York", "new york", "LOS ANGELES", "  Chicago  ",
                 "New York", "new York", "Boston", "chicago", "New York",
                 "Los Angeles", "new york", "Boston", "boston", "Chicago",
                 "New York", "New York", "Los Angeles", " BOSTON ", None, "Chicago"],
        "Salary": [50000, 60000, 55000, 45000, 70000, 50000, 80000,
                   65000, 60000, 90000, 70000, 72000, 80000, None,
                   58000, 50000, 62000, 75000, 85000, 48000],
        "Phone": ["123-456-7890", "234-567-8901", "345-678-9012",
                  "456-789-0123", "567-890-1234", "123-456-7890",
                  "678-901-2345", "789-012-3456", "234-567-8901",
                  "890-123-4567", "567-890-1234", "901-234-5678",
                  "678-901-2345", "012-345-6789", "111-222-3333",
                  "123-456-7890", "222-333-4444", "333-444-5555",
                  "444-555-6666", "555-666-7777"],
    }
    return pd.DataFrame(data)


def display_section(title):
    """Display a formatted section header."""
    print(f"\n{'=' * 65}")
    print(f"   {title}")
    print(f"{'=' * 65}")


def step1_inspect_data(df):
    """Step 1: Inspect the dirty dataset."""
    display_section("📋 STEP 1: INSPECTING THE DIRTY DATA")
    print(f"\n   Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n   First 10 rows:")
    print(df.head(10).to_string())
    print(f"\n   Data Types:")
    print(df.dtypes.to_string())
    return df


def step2_handle_missing(df):
    """Step 2: Handle missing values."""
    display_section("❓ STEP 2: HANDLING MISSING VALUES")

    missing = df.isnull().sum()
    print(f"\n   Missing values per column:")
    for col in df.columns:
        if missing[col] > 0:
            print(f"     ⚠️ {col}: {missing[col]} missing")

    # Fill missing values
    df["Name"] = df["Name"].fillna("Unknown")
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Email"] = df["Email"].fillna("unknown@email.com")
    df["City"] = df["City"].fillna("Unknown")
    df["Salary"] = df["Salary"].fillna(df["Salary"].median())

    print(f"\n   ✅ Missing values handled:")
    print(f"     • Name: filled with 'Unknown'")
    print(f"     • Age: filled with median ({df['Age'].median():.0f})")
    print(f"     • Email: filled with 'unknown@email.com'")
    print(f"     • City: filled with 'Unknown'")
    print(f"     • Salary: filled with median (₹{df['Salary'].median():,.0f})")

    remaining = df.isnull().sum().sum()
    print(f"\n   Remaining missing values: {remaining}")
    return df


def step3_remove_duplicates(df):
    """Step 3: Remove duplicate rows."""
    display_section("🔄 STEP 3: REMOVING DUPLICATES")

    before = len(df)

    # Standardize before checking duplicates
    df_check = df.copy()
    df_check["Name"] = df_check["Name"].str.strip().str.lower()
    df_check["Email"] = df_check["Email"].str.strip().str.lower()

    # Find duplicates based on standardized name and email
    duplicates = df_check.duplicated(subset=["Name", "Email"], keep="first")
    dup_count = duplicates.sum()

    print(f"\n   Rows before: {before}")
    print(f"   Duplicate rows found: {dup_count}")

    # Remove duplicates
    df = df[~duplicates].reset_index(drop=True)

    print(f"   Rows after: {len(df)}")
    print(f"   ✅ Removed {dup_count} duplicate rows")
    return df


def step4_standardize_text(df):
    """Step 4: Standardize text columns."""
    display_section("📝 STEP 4: STANDARDIZING TEXT")

    print("\n   Before standardization:")
    print(f"     Names: {df['Name'].head(5).tolist()}")
    print(f"     Cities: {df['City'].head(5).tolist()}")
    print(f"     Emails: {df['Email'].head(5).tolist()}")

    # Strip whitespace and title case names
    df["Name"] = df["Name"].str.strip().str.title()

    # Standardize cities: strip, title case
    df["City"] = df["City"].str.strip().str.title()

    # Standardize emails: strip, lowercase
    df["Email"] = df["Email"].str.strip().str.lower()

    print("\n   After standardization:")
    print(f"     Names: {df['Name'].head(5).tolist()}")
    print(f"     Cities: {df['City'].head(5).tolist()}")
    print(f"     Emails: {df['Email'].head(5).tolist()}")

    print("\n   ✅ Text standardized:")
    print("     • Names: trimmed + Title Case")
    print("     • Cities: trimmed + Title Case")
    print("     • Emails: trimmed + lowercase")
    return df


def step5_final_review(df):
    """Step 5: Final review of cleaned data."""
    display_section("✅ STEP 5: FINAL CLEANED DATASET")
    print(f"\n   Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    print(f"\n   Cleaned Data:")
    print(df.to_string())
    return df


def explain_why_cleaning_matters():
    """Explain why data cleaning is important."""
    display_section("📚 WHY DATA CLEANING MATTERS")
    print("""
   Data cleaning is one of the most critical steps in any data science
   or ML pipeline. Here's why:

   1. GARBAGE IN, GARBAGE OUT (GIGO)
      If the data is dirty, any model trained on it will produce
      unreliable results. Clean data = better predictions.

   2. ACCURATE ANALYSIS
      Missing values and duplicates can skew statistics like mean,
      median, and correlations, leading to wrong conclusions.

   3. CONSISTENCY
      Inconsistent text formats (e.g., "New York" vs "new york" vs
      "NEW YORK") are treated as different categories, inflating
      unique values and confusing algorithms.

   4. EFFICIENCY
      Removing duplicates reduces dataset size and speeds up
      model training without losing information.

   5. TRUST & DECISION-MAKING
      Business decisions based on dirty data can be costly.
      Clean data builds trust in analytics and reporting.

   In real-world projects, data scientists spend 60-80% of their
   time on data cleaning and preprocessing. It's not glamorous,
   but it's the foundation of good data science!
    """)


def main():
    print("=" * 65)
    print("       🩺  DATA DOCTOR - Dataset Cleaning  🩺")
    print("=" * 65)

    # Create dirty dataset
    df = create_dirty_dataset()

    # Step 1: Inspect
    df = step1_inspect_data(df)

    # Step 2: Handle Missing Values
    df = step2_handle_missing(df)

    # Step 3: Remove Duplicates
    df = step3_remove_duplicates(df)

    # Step 4: Standardize Text
    df = step4_standardize_text(df)

    # Step 5: Final Review
    df = step5_final_review(df)

    # Save cleaned data
    df.to_csv("cleaned_data.csv", index=False)
    print("\n   💾 Cleaned data saved as 'cleaned_data.csv'")

    # Explain why cleaning matters
    explain_why_cleaning_matters()

    print("=" * 65)
    print("   ✅ Data Doctor treatment complete!")
    print("=" * 65)


if __name__ == "__main__":
    main()
