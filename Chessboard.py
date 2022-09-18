import tkinter as tk

from PIL import ImageTk, Image

notation_mapper = {
    0: "a",
    1: "b",
    2: "c",
    3: "d",
    4: "e",
    5: "f",
    6: "g",
    7: "h",
}
TEST_STRING = 'r n b q k b n r\np p p p p p p p\n. . . . . . . .\n. . . . . . . .\n. . . . . . . .\n. . . . . . . .\nP P P P P P P P\nR N B Q K B N R\n'
TEST_STRING2 = 'r n b q k b n r\np p p p p p p p\n. . . . . . . .\n. . . . . . . .\n. . . . . . . .\n. . . . . . . P\nP P P P P P P .\nR N B Q K B N R\n'


class Chessboard(tk.Frame):
    SQUARE_WIDTH, SQUARE_HEIGHT = 80, 80
    pics = {}

    def __init__(self, parent):
        tk.Frame.__init__(self, parent)

        self.canvas = tk.Canvas(self, width=8*self.SQUARE_WIDTH, height=8 * self.SQUARE_HEIGHT)
        self.canvas.pack(side="top", fill="both", anchor="c", expand=True)
        self.canvas.bind("<Button-1>", self.click)

        for i in range(8):
            for j in range(8):
                if (i + j) % 2 == 0:
                    bg_color = "#BEA380"  # light squares
                else:
                    bg_color = "#684A33"  # dark squares
                self.canvas.create_rectangle(i*self.SQUARE_WIDTH, j*self.SQUARE_HEIGHT,
                                             (i+1)*self.SQUARE_WIDTH, (j+1)*self.SQUARE_HEIGHT,
                                             outline="black", fill=bg_color, tags="square")

    def click(self, event):
        cur_row = event.y // self.SQUARE_HEIGHT
        cur_col = event.x // self.SQUARE_WIDTH

        self.canvas.delete("highlight")
        self.canvas.create_rectangle(cur_col * self.SQUARE_WIDTH, cur_row * self.SQUARE_HEIGHT,
                                     (cur_col + 1) * self.SQUARE_WIDTH, (cur_row + 1) * self.SQUARE_HEIGHT,
                                     outline="black", fill="blue", tags="highlight")
        self.canvas.tag_raise("piece")

        print(f"clicked square {notation_mapper[cur_col]}{8-cur_row}")

        if cur_col == 0 and cur_row == 0:
            self.update_pieces(TEST_STRING)
        elif cur_col == 1 and cur_row == 0:
            self.update_pieces(TEST_STRING2)


    def update_pieces(self, str_board):
        self.canvas.delete("piece")

        # convert string to flat 64 sized list
        lst_board = str_board.replace("\n", "").replace(" ", "")
        print(lst_board)

        # go through string and set pieces
        for i, val in enumerate(lst_board):
            cur_row = i // 8
            cur_col = i % 8
            str_piece = ""
            if val == ".":
                continue
            if val.isupper():
                str_piece += "white"
            else:
                str_piece += "black"
            str_piece += val.upper()

            if str_piece not in self.pics:
                img = Image.open(f"assets/{str_piece}.png").convert(mode="RGBA")
                self.pics[str_piece] = ImageTk.PhotoImage(img.resize((70, 70)))
            self.canvas.create_image(round((cur_col+0.5)*self.SQUARE_WIDTH), round((cur_row+0.5)*self.SQUARE_HEIGHT),
                                     image=self.pics[str_piece], tags=(str_piece, "piece"), anchor="c")
