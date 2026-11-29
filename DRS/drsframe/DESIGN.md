# Staff video design system

Fixed rules for `staff_video.py`. The code follows this document: no colour, font, border, shadow
or rounded corner that does not appear here. If something new is needed, update this document
first (see the changelog at the bottom), then the code.

## Character

The dressing-room tactics board: the coach pauses the video, picks up the marker and shows who was
free and who should have closed him down.

- **Direct**: one measure, one sentence, one mark. Nothing that does not help the reading.
- **Readable from three metres**, on a TV or a projector.
- **Factual**: numbers say how much, sentences say who and where. No judging adjectives.
- **Unambiguous**: every colour on the pitch means one thing only.

References: magnetic tactics boards (flat green pitch, white lines, counters in team colours);
the "connect players" convention used by staff video tools (a line between two players with the
distance written on it); PitchKit (restraint: the graphics serve the data, not themselves).

## Do not use

- a dark background with one bright accent; dark mode as the starting point;
- blue or indigo as the interface colour (teams use their own kit colours);
- photographic grass, mowing stripes, gradients, shadows, depth effects;
- rounded boxes, cards, pills, badges;
- all-caps or letter-spaced labels; the middle dot as a separator; arrows inside text;
- weight 700; italics as emphasis; a single coloured word inside a sentence;
- a second font family (serif, monospace or any other).

## Typography

One family, three weights: **IBM Plex Sans Condensed** (SIL OFL, files in `assets/fonts/`).
Weight carries the hierarchy, so the page reads as one voice.

| role | weight | size (pt at 1920x1080) |
|---|---|---|
| episode title, card titles, main number | SemiBold 600 | 30 / 48 / 46 |
| labels, values, team names, outcome | Medium 500 | 15–17 |
| shirt numbers on counters, distances, "free" tag | SemiBold 600 | 10–13 |
| sentences (subtitle, notes on the pitch, cards, legend, axes) | Regular 400 | 12–22 |

Line spacing 1.3 for sentences. Sentence case only. Lines up to 40 characters on the pitch and 70
on cards. A player's name and a distance ("#14 J. Valadon", "9 m") never break across lines.

All text is in English by default (`--lang en`); Italian stays available with `--lang it`.

## Colour

| role | hex |
|---|---|
| frame (everything that is not pitch) | `#D9DCD6` |
| text | `#1B1F1C` |
| secondary text | `#4F5752` |
| track of bars and curve | `#C4C8C1` |
| pitch (board) | `#3F7A4D` |
| pitch lines | `#EEF3EC` |
| chalk: neutral marks on the pitch (trail, protagonist ring, notes) | `#F4F4EE` |
| red marker: space conceded and open passing lanes, the only accent | `#D7263D` |
| ink: matchup links | `#1B1F1C` |
| better than normal (off the pitch only) | `#2E6B3F` |
| in between (off the pitch only) | `#B8860B` |
| teams | `jersey_color` and `number_color` from `match.json` |

### No ambiguous colours

On the pitch, green means pitch and red means open passing lane. A kit may never look like
either, and the two kits may never look like each other. The distance used is the perceptual
"redmean" RGB distance; the threshold is 150.

1. The defending team keeps its real kit unless it looks like the pitch or the red.
2. The attacking team keeps its real kit unless it looks like the pitch, the red or the
   defending kit.
3. A kit that has to change takes the first clear colour from: white, black, sky blue, gold,
   purple, orange. The defending team's replacement also avoids the attacking team's real kit,
   so one change never forces a second one.
4. Shirt numbers keep their real colour when it reads on the kit, otherwise black or white.
5. The team legend (a counter next to each team name) always shows the colour actually drawn.

On the open data this changes only the kits that would clash: Western Sydney red becomes black
(white against a dark kit), Western United green and Brisbane dark grey become black, Macarthur
grey becomes white.

## Marks on the pitch

The pitch answers one question: **who is free, and who is tracking whom**. Three layers, from the
back:

1. **Context**: players away from the action are small, faded counters (55%), with no number and
   no lines.
2. **Matchups**: for the ball carrier, the protagonist and the two most open options, a thick ink
   line to the defender tracking him, with the real distance written on it ("9 m"). On a short
   link the distance sits to the side.
3. **Open passing lanes**: from the ball to the two most open options, a light red corridor and a
   solid red arrow. If the option has no marker or is less than 30% covered, a "free" tag on red.

- Counters in focus: filled discs in the kit colour, dark edge, number in the number colour, drawn
  above the ball.
- Protagonist: hand-drawn chalk ring and name. No other area around players.
- Overlapping counters are pushed apart just enough to read (drawing only; written distances are
  the real ones).
- **Framing**: fixed for the whole clip, on the area of the action (players in focus and ball,
  9 m margin, at least 48 m wide). No camera movement.
- Notes: chalk text, no boxes and no leader lines, in the corner of the frame away from the ball.
- A legend of the three marks sits in the right column.
- Bars: flat rectangles, square corners, a 1.5 px dark tick at normal (1).
- No shadows, no rounded corners.

## Layout (1920 x 1080)

```
+---------------------------------------------------------------+
| 19'  Auckland FC defending against Melbourne V FC  Ends in a shot|
| Ball carry by #14 J. Valadon. Episode 5 of 10                  |
+----------------------------------------+----------------------+
|                                        | Space conceded       |
|        PITCH / BOARD (~70%)            | over 4 times         |
|                                        | [bar]                |
|                                        | To the ball carrier  |
|                                        | On passing lanes     |
|                                        | danger line, legend  |
+----------------------------------------+----------------------+
| space conceded over time                                       |
+---------------------------------------------------------------+
```
Everything is left-aligned except the outcome and team names (top right).

## Changelog

- 2026-11-29: first version. Coach's board, IBM Plex Sans Condensed + IBM Plex Serif, real kit
  colours, flat pitch. Replaced the "daylight pitch" style with Barlow.
- 2026-11-29: lighter hand-drawn stroke, chalk notes with a pitch-coloured halo, kit legend on the
  comparison card.
- 2026-11-29: calmer pitch. Removed the "area" rings around players and the thin lines for every
  marking. Three layers: faded context, matchups with distance, open passing lanes as corridor +
  arrow. Fixed framing on the action; overlapping counters pushed apart; legend of the marks.
- 2026-11-29: one font family (IBM Plex Sans Condensed Regular/Medium/SemiBold): the serif/condensed
  switch broke the reading. Kit colours can no longer be confused with the pitch, the red or each
  other. English by default. Shirt numbers drawn above the ball; integer seconds on the time axis.
