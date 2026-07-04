import os
import shutil

def make_folder(path):

    if not os.path.exists(path):

        os.makedirs(path)

def copy_image(src,
               cluster,
               output_dir):

    folder=os.path.join(
        output_dir,
        f"person_{cluster}"
    )

    make_folder(folder)

    shutil.copy(src,folder)