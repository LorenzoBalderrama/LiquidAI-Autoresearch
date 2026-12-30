def book_room(room, date, seats):
    if seats > 12:
        raise ValueError("Capacity exceeded")
    return {"room": room, "date": date, "seats": seats}


def leave_note(recipient, message, priority):
    return {"recipient": recipient, "message": message, "priority": priority}
