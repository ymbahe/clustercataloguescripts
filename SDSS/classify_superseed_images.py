"""Visual classification script for GAMA group seeds"""

import numpy as np
import os

from astropy.table import Table
from tkinter import *
from PIL import ImageTk, Image

from pdb import set_trace

superseed_file = 'S2-10p55-SuperSeeds-Initial.dat'
record_file = 'S2-10p55-SuperSeeds_Visual-Classification-O26.dat'
prefix = 'S2'

class Classifier:

    def __init__(self, workdir):
        self.workdir = workdir
        self.input_file = f'{workdir}/{superseed_file}'
        self.record_file = f'{workdir}/{record_file}'

        # Read galaxy indices to process
        objs = Table.read(self.input_file, format='ascii')
        self.inds = objs['GalaxyIndex'].value
        self.sinds = objs['SeedIndex'].value
        
        self.set_up_record()

        self.ii = -1

    def set_up_frame(self):
        """Set up the display frame."""
        root = Tk('scaling')
        root.geometry("800x700")#+300+150")
        root.resizable(width=True, height=True)

        top_frame = Frame()
        main_frame = Frame(height=30, width=100)#bg='blue')

        top_frame.pack(side='top', fill='both', expand=True)
        main_frame.pack(side='bottom', fill='both', expand=True)

        self.root = root
        self.top_frame = top_frame
        self.main_frame = main_frame
        self.panel = None

        self.cenflag = IntVar()
        #self.censeed = IntVar()
        self.problem = IntVar()
        self.comment = IntVar()
        self.interloper = IntVar()
        #self.censeed.set(-1)

    def define_elements(self):
        """Define the interactive elements."""

        tf = self.top_frame

        # Go back to previous image
        Button(tf, text='Previous',
            command=lambda:self.goto_img(relative=-1)).pack(side=LEFT)

        # Main evaluation inputs
        Checkbutton(tf, text="Problem?", variable=self.problem,
            onvalue=1, offvalue=0).pack(side=LEFT)
        Checkbutton(tf, text="Comment?", variable=self.comment,
            onvalue=1, offvalue=0).pack(side=LEFT)

        Checkbutton(tf, text="Other LoS structure?", variable=self.interloper,
            onvalue=1, offvalue=0).pack(side=LEFT)

        Label(tf, text="Central score:").pack(side=LEFT)
        Radiobutton(tf, text="0", variable=self.cenflag, value=0).pack(side=LEFT)
        Radiobutton(tf, text="1", variable=self.cenflag, value=1).pack(side=LEFT)
        Radiobutton(tf, text="2", variable=self.cenflag, value=2).pack(side=LEFT)
        Radiobutton(tf, text="3", variable=self.cenflag, value=3).pack(side=LEFT)

        Label(tf, text='Central:').pack(side=LEFT)
        self.censeed = Entry(tf, text="Central", width=6)
        self.censeed.pack(side=LEFT)

        self.goto = Entry(tf, text="Jump to", width=6)
        self.goto.pack(side=LEFT)
        Button(tf, text="Jump to",
            command=lambda:self.goto_img(int(self.goto.get()))).pack(side=LEFT)

        Button(tf, text='Save', command=self.save).pack(side=LEFT)

        Button(tf, text='Next image',
            command=lambda:self.goto_img(relative=1)).pack(side=LEFT)


    def goto_img(self, ii_new=None, relative=0):
        """Move on to another image."""

        # First, record the current state of variables, so we don't lose them
        self.record_state()

        print(relative)

        if ii_new is None:
            self.ii += relative
        else:
            self.ii = np.nonzero(self.sinds == ii_new)[0][0]

        self.iiseed = self.sinds[self.ii]
        self.iseed = self.inds[self.ii]
        
        # Re-set the values for the coming image appropriately
        self.initialize_values()
                
        if self.panel is not None:
            self.panel.destroy()
        
        ind = self.inds[self.ii]
        filename = (
            f'{self.workdir}/IMAGES/SeedMapsV3/{prefix}/'
            f'Seed_S{self.iiseed}_G{self.iseed}.png'
        )
        #    f'/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS/'
        #    f'IMAGES/SeedMapsV2/WBJ/Seed_W{self.iiseed}_WBJ10937.png'
        #)

        img = Image.open(filename)
        cimg = img.copy()
        photo = ImageTk.PhotoImage(img)

        self.panel = Label(self.root, image=photo)
        self.panel.image = img
        self.panel.bind('<Configure>', self.resize_image)
        self.panel.pack(fill=BOTH, expand=YES)
        self.cimg = cimg

    def initialize_values(self):
        if self.record['CenFlag'][self.ii] < 0:
            self.cenflag.set(0)
            self.censeed.delete(0, END)
            self.problem.set(0)
            self.comment.set(0)
            self.interloper.set(0)
        else:
            self.cenflag.set(self.record['CenFlag'][self.ii])
            self.censeed.delete(0, END)
            self.censeed.insert(0, self.record['CenSeed'][self.ii])
            self.problem.set(self.record['Problem'][self.ii])
            self.comment.set(self.record['Comment'][self.ii])
            self.interloper.set(self.record['Interloper'][self.ii])


    def set_up_record(self):
        """Set up the record dict.

        We either read in the previously started file from disk, if it exists,
        or start a new one if not.
        """
        if os.path.isfile(self.record_file):
            record = Table.read(self.record_file, format='ascii')
            print("Read old data")
            if len(record) != len(self.inds):
                print("Inconsistent record!!")
                set_trace()
        else:
            record = Table()
            record['Index'] = self.inds
            record['SeedIndex'] = self.sinds
            num = len(self.inds)
            record['CenFlag'] = np.zeros(num, dtype=int) - 1
            record['CenSeed'] = np.zeros(num, dtype=int) - 1
            record['Problem'] = np.zeros(num, dtype=int) - 1
            record['Comment'] = np.zeros(num, dtype=int) - 1
            record['Interloper'] = np.zeros(num, dtype=int) - 1

        self.record = record

    def record_state(self):

        # Can't record a state if there is nothing to record...
        if self.ii < 0: return

        self.record['CenFlag'][self.ii] = self.cenflag.get()
        self.record['Problem'][self.ii] = self.problem.get()
        self.record['Comment'][self.ii] = self.comment.get()
        self.record['Interloper'][self.ii] = self.interloper.get()

        cs = self.censeed.get()
        self.censeed.delete(0, END)
        if cs == '':
            self.record['CenSeed'][self.ii] = -1
        else:
            self.record['CenSeed'][self.ii] = int(cs)


    def save(self):
        """Write the record to a file."""
        self.record.write(self.record_file, format='ascii', overwrite=True)
        print(f"Wrote to '{self.record_file}'.")

    def resize_image(self, event):
        """Resize the image following a change to the window size."""

        # Resize the image to the new size
        new_image = self.cimg.resize((event.width, event.height), Image.LANCZOS)

        # Set the new image as the content. We also register it as an attribute
        # of the panel to avoid undesirable garbage collection
        photo = ImageTk.PhotoImage(new_image, Image.LANCZOS)
        self.panel.config(image=photo)
        self.panel.image = photo


def main():
    workdir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS/'
    xcl = Classifier(workdir)
    xcl.set_up_frame()
    xcl.define_elements()
    xcl.root.mainloop()


if __name__ == '__main__':
    main()
    print(f"Done!")
