"""Domain specs for procedurally generated SQLite databases.

Every domain has the same shape (a parent table, a child table that points at it, and a lookup table the
child points at), but different names, columns and values. Training uses TRAIN_DOMAINS only; the eval
reports in-distribution (fresh databases of train domains) and held-out (EVAL_DOMAINS, never trained on).
"""

DOMAINS = {
    # ---------------------------------------------------------------- train domains
    "retail": dict(
        parent="customers", parent_name="name", parent_group="city", parent_num="loyalty_points", parent_year="signup_year",
        child="orders", child_fk="customer_id", child_amount="total", child_date="order_date", child_cat="channel",
        lookup="products", lookup_name="product_name", lookup_num="unit_price", child_lookup_fk="product_id",
        groups=["Austin", "Denver", "Boston", "Seattle", "Miami", "Chicago"], cats=["web", "store", "phone"],
        lookup_values=["Desk Lamp", "Office Chair", "Monitor Arm", "Keyboard", "Webcam", "Headset", "Mouse Pad", "USB Hub"],
        nouns=("customer", "customers", "order", "orders", "product", "products", "order total", "loyalty points", "city", "sales channel"),
    ),
    "library": dict(
        parent="members", parent_name="full_name", parent_group="branch", parent_num="fines_owed", parent_year="joined_year",
        child="loans", child_fk="member_id", child_amount="days_kept", child_date="loan_date", child_cat="format",
        lookup="books", lookup_name="title", lookup_num="page_count", child_lookup_fk="book_id",
        groups=["Central", "Northside", "Riverside", "Hilltop", "Eastgate"], cats=["hardcover", "paperback", "ebook"],
        lookup_values=["Dune", "Emma", "Ulysses", "Beloved", "Rebecca", "Matilda", "Persuasion", "Middlemarch"],
        nouns=("member", "members", "loan", "loans", "book", "books", "days kept", "fines owed", "branch", "format"),
    ),
    "clinic": dict(
        parent="patients", parent_name="patient_name", parent_group="insurer", parent_num="age", parent_year="first_visit_year",
        child="appointments", child_fk="patient_id", child_amount="fee", child_date="appt_date", child_cat="visit_type",
        lookup="doctors", lookup_name="doctor_name", lookup_num="years_experience", child_lookup_fk="doctor_id",
        groups=["Aetna", "Cigna", "Humana", "Kaiser", "Medicare"], cats=["checkup", "followup", "urgent", "telehealth"],
        lookup_values=["Dr. Patel", "Dr. Okafor", "Dr. Lindqvist", "Dr. Moreau", "Dr. Tanaka", "Dr. Silva"],
        nouns=("patient", "patients", "appointment", "appointments", "doctor", "doctors", "fee", "age", "insurer", "visit type"),
    ),
    "school": dict(
        parent="students", parent_name="student_name", parent_group="house", parent_num="credits", parent_year="enrol_year",
        child="submissions", child_fk="student_id", child_amount="score", child_date="submitted_on", child_cat="kind",
        lookup="courses", lookup_name="course_title", lookup_num="difficulty", child_lookup_fk="course_id",
        groups=["Aurora", "Borealis", "Cedar", "Delta"], cats=["quiz", "essay", "lab", "exam"],
        lookup_values=["Algebra", "Biology", "Chemistry", "History", "Literature", "Physics", "Statistics"],
        nouns=("student", "students", "submission", "submissions", "course", "courses", "score", "credits", "house", "submission kind"),
    ),
    "fleet": dict(
        parent="drivers", parent_name="driver_name", parent_group="depot", parent_num="rating", parent_year="hired_year",
        child="trips", child_fk="driver_id", child_amount="distance_km", child_date="trip_date", child_cat="cargo_type",
        lookup="vehicles", lookup_name="plate", lookup_num="capacity_kg", child_lookup_fk="vehicle_id",
        groups=["North", "South", "Harbor", "Airport", "Valley"], cats=["food", "parcel", "furniture", "medical"],
        lookup_values=["TRK-101", "TRK-202", "VAN-303", "VAN-404", "TRK-505", "VAN-606"],
        nouns=("driver", "drivers", "trip", "trips", "vehicle", "vehicles", "distance in km", "rating", "depot", "cargo type"),
    ),
    "studio": dict(
        parent="artists", parent_name="stage_name", parent_group="genre", parent_num="followers_k", parent_year="debut_year",
        child="streams", child_fk="artist_id", child_amount="minutes", child_date="stream_date", child_cat="platform",
        lookup="albums", lookup_name="album_title", lookup_num="track_count", child_lookup_fk="album_id",
        groups=["jazz", "techno", "folk", "hiphop", "classical"], cats=["mobile", "desktop", "car", "tv"],
        lookup_values=["Blue Hour", "Static", "Northern Lights", "Paper Moon", "Overflow", "Saltwater"],
        nouns=("artist", "artists", "stream", "streams", "album", "albums", "minutes streamed", "followers (thousands)", "genre", "platform"),
    ),
    "gym": dict(
        parent="clients", parent_name="client_name", parent_group="plan", parent_num="weight_kg", parent_year="joined_year",
        child="sessions", child_fk="client_id", child_amount="calories", child_date="session_date", child_cat="activity",
        lookup="trainers", lookup_name="trainer_name", lookup_num="hourly_rate", child_lookup_fk="trainer_id",
        groups=["basic", "premium", "student", "family"], cats=["yoga", "spin", "weights", "swim"],
        lookup_values=["Ava", "Bruno", "Chloe", "Dmitri", "Esme", "Farid"],
        nouns=("client", "clients", "session", "sessions", "trainer", "trainers", "calories burned", "weight in kg", "plan", "activity"),
    ),
    # ---------------------------------------------------------------- held-out eval domains
    "brewery": dict(
        parent="pubs", parent_name="pub_name", parent_group="region", parent_num="seats", parent_year="opened_year",
        child="deliveries", child_fk="pub_id", child_amount="litres", child_date="delivered_on", child_cat="container",
        lookup="beers", lookup_name="beer_name", lookup_num="abv_tenths", child_lookup_fk="beer_id",
        groups=["Coastal", "Highlands", "Midlands", "Lowlands"], cats=["keg", "cask", "bottle"],
        lookup_values=["Pale Ember", "Stout Harbor", "Wheat Field", "Red Fox", "Night Owl", "Golden Hop"],
        nouns=("pub", "pubs", "delivery", "deliveries", "beer", "beers", "litres", "seats", "region", "container"),
    ),
    "observatory": dict(
        parent="astronomers", parent_name="astronomer", parent_group="institute", parent_num="papers", parent_year="phd_year",
        child="observations", child_fk="astronomer_id", child_amount="exposure_s", child_date="observed_on", child_cat="band",
        lookup="telescopes", lookup_name="telescope", lookup_num="aperture_cm", child_lookup_fk="telescope_id",
        groups=["Caltech", "ESO", "Kavli", "Max Planck", "NAOJ"], cats=["optical", "infrared", "radio"],
        lookup_values=["Keck I", "Subaru", "VLT-UT2", "Gemini N", "Hale", "Lovell"],
        nouns=("astronomer", "astronomers", "observation", "observations", "telescope", "telescopes", "exposure in seconds", "papers", "institute", "band"),
    ),
    "harbor": dict(
        parent="ships", parent_name="ship_name", parent_group="flag", parent_num="crew_size", parent_year="built_year",
        child="dockings", child_fk="ship_id", child_amount="tonnage", child_date="docked_on", child_cat="berth_type",
        lookup="cranes", lookup_name="crane_code", lookup_num="lift_tonnes", child_lookup_fk="crane_id",
        groups=["Panama", "Liberia", "Malta", "Norway", "Greece"], cats=["container", "bulk", "tanker"],
        lookup_values=["CR-A1", "CR-B2", "CR-C3", "CR-D4", "CR-E5"],
        nouns=("ship", "ships", "docking", "dockings", "crane", "cranes", "tonnage", "crew size", "flag", "berth type"),
    ),
}

TRAIN_DOMAINS = ["retail", "library", "clinic", "school", "fleet", "studio", "gym"]
EVAL_DOMAINS = ["brewery", "observatory", "harbor"]

FIRST = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lena", "Milo", "Nia", "Omar",
         "Pia", "Quin", "Rosa", "Sam", "Tara", "Uma", "Vic", "Wren", "Xia", "Yuri", "Zoe"]
LAST = ["Abbott", "Baker", "Chen", "Diaz", "Evans", "Fischer", "Garcia", "Hughes", "Ito", "Jensen", "Khan", "Lopez",
        "Moreno", "Novak", "Okoro", "Price", "Quinn", "Rossi", "Singh", "Tran", "Usman", "Vega", "Weber", "Young"]
