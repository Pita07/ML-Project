# Purpose: Draw a message using turtle graphics, separately from the machine learning experiments.
# Generative AI disclosure: ChatGPT/Codex assisted with this file's review and documentation.

import turtle

STROKES = {
    'A': [(0, 0), (0.5, 1), (1, 0), None, (0.2, 0.4), (0.8, 0.4)],
    'E': [(1, 1), (0, 1), (0, 0), (1, 0), None, (0, 0.5), (0.7, 0.5)],
    'I': [(0.2, 1), (0.8, 1), None, (0.5, 1), (0.5, 0), None, (0.2, 0), (0.8, 0)],
    'L': [(0, 1), (0, 0), (1, 0)],
    'M': [(0, 0), (0, 1), (0.5, 0.4), (1, 1), (1, 0)],
    'N': [(0, 0), (0, 1), (1, 0), (1, 1)],
    'O': [(0.3, 0), (0, 0.3), (0, 0.7), (0.3, 1), (0.7, 1), (1, 0.7), (1, 0.3), (0.7, 0), (0.3, 0)],
    'P': [(0, 0), (0, 1), (0.7, 1), (1, 0.85), (1, 0.65), (0.7, 0.5), (0, 0.5)],
    'R': [(0, 0), (0, 1), (0.7, 1), (1, 0.85), (1, 0.65), (0.7, 0.5), (0, 0.5), None, (0.5, 0.5), (1, 0)],
    'S': [(1, 0.85), (0.7, 1), (0.3, 1), (0, 0.85), (0, 0.65), (1, 0.35), (1, 0.15), (0.7, 0), (0.3, 0), (0, 0.15)],
    'T': [(0, 1), (1, 1), None, (0.5, 1), (0.5, 0)],
    'U': [(0, 1), (0, 0.2), (0.2, 0), (0.8, 0), (1, 0.2), (1, 1)],
    'V': [(0, 1), (0.5, 0), (1, 1)],
    'X': [(0, 1), (1, 0), None, (1, 1), (0, 0)],
    '?': [(0, 0.75), (0.2, 1), (0.8, 1), (1, 0.75), (1, 0.5), (0.5, 0.5), None, (0.5, 0.2), (0.5, 0)],
    ' ': []
}

text = "USEI O TURTLE, POSSO TER MAIS UM VALOR NO EXAME?"

screen = turtle.Screen()
t = turtle.Turtle()
t.speed(0)

margin = 40
usable_width = screen.window_width() - (margin * 2)
spacing_ratio = 0.3  # Space between letters relative to letter width

total_units = len(text) + (len(text) - 1) * spacing_ratio
char_width = min(50, usable_width / max(1, total_units))  # Cap max width at 50px
char_height = char_width * 1.6
spacing = char_width * spacing_ratio

# Center the string horizontally and vertically
start_x = -((len(text) * char_width) + ((len(text) - 1) * spacing)) / 2
start_y = -char_height / 2

for i, char in enumerate(text.upper()):
    base_x = start_x + i * (char_width + spacing)
    t.penup()
    for point in STROKES.get(char, []):
        if point is None:
            t.penup()
        else:
            x = base_x + (point[0] * char_width)
            y = start_y + (point[1] * char_height)
            t.goto(x, y)
            t.pendown()

t.hideturtle()
turtle.done()