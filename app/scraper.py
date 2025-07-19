import re

import requests
from bs4 import BeautifulSoup, Comment

URL = "https://www.fi.muni.cz/catalogue-current/?all=1"


# noinspection PyArgumentList
def scrape_courses():
    response = requests.get(URL)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    start = soup.find(string=lambda text: isinstance(text, Comment) and "BEGIN COURSES LIST" in text)
    end = soup.find(string=lambda text: isinstance(text, Comment) and "END COURSES LIST" in text)

    if not start or not end:
        print("Course list markers not found")
        return []

    courses = []
    # Collect all elements between start and end
    for elem in start.find_all_next():
        if elem == end:
            break
        if elem.name == "h3":
            course = {}
            code_tag = elem.find("a")
            if not code_tag:
                continue

            course["course_code"] = code_tag.text.strip()
            course["course_name"] = elem.get_text(separator=" ", strip=True).replace(course["course_code"], "").strip()
            course["course_link"] = code_tag["href"]

            # Get tags (exam type, range, credits, semester)
            p_tag = elem.find_next_sibling("p")
            tags = [span.get_text(strip=True) for span in p_tag.find_all("span", class_="tag")] if p_tag else []

            if tags and len(tags) > 1:
                course["completion"] = tags[0]
                course["semester"] = tags[3]

            range_tag = next((t for t in tags if re.match(r"^\d+/\d+$", t)), None)
            range_sum = int(range_tag.split("/")[0]) if range_tag else 0

            credit_tag = next((t for t in tags if "kr" in t), None)
            credit_value = int(re.search(r"\d+", credit_tag).group()) if credit_tag else 0

            number_of_credits = range_sum + credit_value
            course["credits"] = number_of_credits

            ul_tag = p_tag.find_next_sibling("ul") if p_tag else None
            if ul_tag:
                for li in ul_tag.find_all("li"):
                    strong = li.find("strong")
                    if strong:
                        key = strong.get_text(strip=True).replace(":", "")
                        code_tag = li.find("code")
                        em_tag = li.find("em")

                        if code_tag:
                            course[key] = code_tag.get_text(separator=" ", strip=True)
                        else:
                            value = li.get_text(separator=" ", strip=True).replace(strong.get_text(strip=True), "").strip()
                            course[key] = value

                        if em_tag:
                            course[f"{key}_comment"] = em_tag.get_text(separator=" ", strip=True)
                    else:
                        course.setdefault("Teachers", []).append(li.get_text(strip=True))

            courses.append(course)

    return courses


if __name__ == "__main__":
    data = scrape_courses()
    for course in data[:3]:
        print(course)